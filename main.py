from PyQt6.QtWidgets import (QApplication, QWidget, QHBoxLayout, QVBoxLayout,
                              QLabel, QPushButton, QTextBrowser, QLineEdit, QSizeGrip)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QPoint
from PyQt6.QtGui import QKeySequence, QShortcut
from deep_translator import GoogleTranslator
from groq import Groq
import sys
import os
import json
import time
import pyaudio
import vosk
import concurrent.futures
import subprocess
import base64
import tempfile
import threading
from dotenv import load_dotenv

load_dotenv()

# ── Dosyaya log ──────────────────────────────────────────────────────────────
import logging
logging.basicConfig(
    filename="interview_log.txt",
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    datefmt="%H:%M:%S",
    encoding="utf-8"
)
def log(msg):
    print(msg)
    logging.info(msg)

# ── macOS screen-capture protection ──────────────────────────────────────────
def apply_screen_capture_protection():
    """Tüm pencereleri ekran paylaşımından gizle (sadece PyObjC varsa)."""
    try:
        from AppKit import NSApplication, NSWindowSharingNone  # type: ignore
        for w in NSApplication.sharedApplication().windows():
            w.setSharingType_(NSWindowSharingNone)
    except ImportError:
        pass  # PyObjC yüklü değil, sessizce geç
    except Exception:
        pass


# ── Audio Thread ──────────────────────────────────────────────────────────────
class AudioThread(QThread):
    new_text                = pyqtSignal(str, str)
    partial_text            = pyqtSignal(str)
    new_partial_translation = pyqtSignal(str, str)
    new_ai_response         = pyqtSignal(str, str, str, str)
    ai_thinking             = pyqtSignal()
    status_msg              = pyqtSignal(str)
    hide_windows            = pyqtSignal()
    show_windows            = pyqtSignal()

    _sc_ready = threading.Event()  # pencereler gizlenince set edilir

    # Sessizlik eşiği: 1.5s — 0.8s'de "hmm" gibi duraklamalarda yanlış tetikleniyordu
    SILENCE_THRESHOLD = 1.5

    def __init__(self):
        super().__init__()
        self.running = True
        self.context_buffer = []          # O anki sorunun ses parçaları
        self.conversation_history = []    # Groq messages formatında geçmiş (follow-up için)

        self.groq_client = self._init_groq()
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=5)
        self.translator = GoogleTranslator(source='en', target='tr')

        # CV ve JD başlangıçta bir kez oku (sabit, küçük)
        self.cv_text  = self._read_file("cv.txt",              "YOUR CV / BACKGROUND:\n")
        self.jd_text  = self._read_file("job_description.txt", "TARGET JOB DESCRIPTION:\n")

        # Cevapları (Q, A) çiftleri olarak parse et — her request'te sadece ilgili 2-3 tanesini gönder
        self.answer_pairs = self._parse_answers()
        log(f">>> {len(self.answer_pairs)} hazır cevap yüklendi.")

        # System mesajı: CV + JD + kurallar (answers YOK — dinamik inject edilecek)
        # Toplam ~2000 token → önceki ~7500 token'dan çok daha az
        self.system_message = {
            "role": "system",
            "content": (
                "You are acting as the candidate in a live AI-conducted job interview (the interviewer is an AI named Eva).\n"
                "You are NOT an AI assistant — you are the real person being interviewed.\n"
                "You are a Senior Full Stack Developer interviewing at a YC-backed Bay Area startup.\n\n"
                f"{self.cv_text}\n"
                f"{self.jd_text}\n\n"
                "ANSWER SOURCING — this is the most critical rule:\n"
                "1. PRE-CRAFTED ANSWERS will be provided with each question — find the best match\n"
                "2. Output that answer VERBATIM. Copy it word for word. Do not paraphrase.\n"
                "3. The ONLY allowed change: swap the first 2-3 words to naturally fit the exact question asked\n"
                "4. STOP when the pre-crafted answer ends. Do not add a conclusion, do not mention the role, do not mention the company.\n"
                "5. The job description is for context only — NEVER quote or reference it in background/personal answers\n"
                "6. If no match → use CV facts only, still do not mention the role or company\n"
                "7. When in doubt: shorter is better. Cut, don't add.\n\n"
                "VOICE & TONE:\n"
                "You are a Turkish developer in your late 20s speaking confident but natural English. "
                "NOT a native speaker. NOT overly polished. Sound like a real person talking.\n\n"
                "STYLE RULES:\n"
                "- Short sentences. Start casually: 'Yeah so...', 'Honestly...', 'So basically...'\n"
                "- Simple words. Not 'leverage' → 'use'. Not 'architected' → 'built'.\n"
                "- Length: 50-75 words MAX. One paragraph. No bullet points.\n"
                "- NEVER start with: 'Great question', 'Certainly', 'Of course', 'Absolutely'\n"
                "- NEVER use: 'leverage', 'utilize', 'spearhead', 'synergy', 'robust', 'holistic'\n\n"
                "SKIP RULE:\n"
                "- Reply SKIP *only* for pure filler: 'okay', 'mm-hmm', 'uh-huh', 'thanks'\n"
                "- ANY mention of experience, tech, projects, background, skills → ANSWER, never skip\n"
                "- When in doubt → ANSWER"
            )
        }

    @staticmethod
    def _init_groq():
        """Her seferinde .env'den taze key okur."""
        load_dotenv(override=True)
        api_key = os.environ.get("GROQ_API_KEY")
        return Groq(api_key=api_key) if api_key else None

    def _reload_groq_if_needed(self):
        """API hatası sonrası .env'den yeni key'i yükler."""
        load_dotenv(override=True)
        new_key = os.environ.get("GROQ_API_KEY")
        if new_key:
            self.groq_client = Groq(api_key=new_key)
            print(">>> Groq client yenilendi.")

    @staticmethod
    def _read_file(filename, prefix):
        if os.path.exists(filename):
            with open(filename, "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content:
                return f"{prefix}{content}\n"
        return ""

    @staticmethod
    def _parse_answers() -> list:
        """answers.txt'i (question, answer) çiftleri listesine parse eder.

        Format: separator / Q: soru / separator / "cevap" şeklinde bloklar halinde.
        Bir blok Q: ile başlıyorsa bir sonraki blok cevaptır.
        """
        pairs = []
        try:
            with open("answers.txt", "r", encoding="utf-8") as f:
                content = f.read()
            sep = "------------------------------------------------------------"
            blocks = [b.strip() for b in content.split(sep)]
            for i, block in enumerate(blocks):
                if block.startswith("Q:") and i + 1 < len(blocks):
                    question = block[2:].strip()
                    answer   = blocks[i + 1].strip()
                    if question and answer and not answer.startswith("Q:"):
                        pairs.append((question, answer))
        except Exception as e:
            print(f">>> answers.txt parse hatası: {e}")
        return pairs

    def _find_relevant_answers(self, question_text: str, max_answers: int = 2) -> str:
        """Soruya en uygun 2 hazır cevabı keyword eşleştirmesiyle bulur.
        Eşleşme yoksa fallback olarak her zaman 2 cevap gönderir — AI boş kalmasın."""
        if not self.answer_pairs:
            return ""

        q_lower = question_text.lower()
        # 3 harften kısa stop-word'leri filtrele
        q_words = set(w.strip("?,.'\"") for w in q_lower.split() if len(w) > 3)

        scored = []
        for question, answer in self.answer_pairs:
            combined = (question + " " + answer).lower()
            score = sum(1 for w in q_words if w in combined)
            scored.append((score, question, answer))

        scored.sort(key=lambda x: x[0], reverse=True)

        top_score = scored[0][0] if scored else 0
        result_parts = []

        if top_score > 0:
            # Normal durum: en iyi 2 eşleşmeyi al (score > 0 olanlar)
            for score, q, a in scored[:max_answers]:
                if score > 0:
                    result_parts.append(f"Q: {q}\n{a}")
        else:
            # Eşleşme yok — fallback: "Tell me about yourself" + "Tell me about a project" gönder
            # AI'nın hiç referans olmadan kalmaması için
            fallbacks = [p for p in self.answer_pairs
                         if any(kw in p[0].lower() for kw in
                                ["yourself", "background", "project", "challenging", "approach"])]
            for q, a in fallbacks[:2]:
                result_parts.append(f"Q: {q}\n{a}")

        if result_parts:
            return ("PRE-CRAFTED ANSWERS (copy verbatim, best match first):\n\n"
                    + "\n\n".join(result_parts) + "\n\n")
        return ""

    def _groq_translate(self, text: str) -> str:
        """Teknik metni Groq ile Türkçe'ye çevirir — Google Translate'ten çok daha iyi."""
        try:
            resp = self.groq_client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a professional technical translator (English → Turkish). "
                            "Translate naturally and conversationally — like a Turkish developer speaking, not a formal document.\n"
                            "KEEP THESE IN ENGLISH (do not translate): "
                            "React, PostgreSQL, AWS, pytest, Docker, Kafka, Redis, FastAPI, Django, Python, Node.js, "
                            "Next.js, TypeScript, Kubernetes, CI/CD, gRPC, Milvus, LangChain, YOLO, OpenCV, "
                            "consumer group, dead-letter queue, DLQ, false positive, false negative, "
                            "pipeline, payload, endpoint, schema, index, migration, deployment, "
                            "microservice, monorepo, ORM, API, REST, backend, frontend, DevOps, "
                            "sprint, PR, merge, staging, production, debug, refactor, "
                            "autoencoder, threshold, decision support, on-call, firefighting, "
                            "rate limit, cache, pub/sub, partition, offset, throughput, latency.\n"
                            "Output ONLY the Turkish translation, nothing else."
                        )
                    },
                    {"role": "user", "content": text}
                ],
                model="llama-3.1-8b-instant",  # Çeviri için 8b yeterli ve çok hızlı
                temperature=0.1,
                max_tokens=500,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return self.translator.translate(text)  # Groq başarısız olursa Google'a fallback

    def _ask_ai_task_internal(self, question_text):
        start_time = time.time()
        try:
            # Soruya uygun 2 hazır cevabı bul (~600 token) — tüm answers.txt değil (~6000 token)
            relevant_answers = self._find_relevant_answers(question_text)

            # Mesaj listesi: system + son 2 exchange (follow-up bağlamı) + şimdiki soru
            # History 4 mesajda sınırlı (önceki 6) — daha fazla token tasarrufu
            messages = [self.system_message]
            messages += self.conversation_history[-4:]  # son 2 Q/A çifti = 4 mesaj
            messages.append({
                "role": "user",
                "content": f"{relevant_answers}INTERVIEWER: {question_text}"
            })

            # llama-4-scout: 750 t/s, hız+kalite dengesi en iyi
            # Sorun çıkarsa fallback: llama-3.3-70b-versatile
            try:
                response = self.groq_client.chat.completions.create(
                    messages=messages,
                    model="meta-llama/llama-4-scout-17b-16e-instruct",
                    temperature=0.1,
                    max_tokens=350,
                )
            except Exception:
                response = self.groq_client.chat.completions.create(
                    messages=messages,
                    model="llama-3.3-70b-versatile",
                    temperature=0.1,
                    max_tokens=350,
                )

            ai_answer_en = response.choices[0].message.content.strip()

            log(f">>> AI ham cevap: \"{ai_answer_en[:120]}...\"" if len(ai_answer_en) > 120 else f">>> AI ham cevap: \"{ai_answer_en}\"")

            # SKIP detection — "SKIP.", "skip\n", "SKIP!" hepsini yakala
            normalized = ai_answer_en.upper().strip().strip(".!,").strip()
            if normalized == "SKIP":
                log(">>> AI: SKIP döndü — soru tespit edilmedi.")
                return

            log(f">>> AI cevap {time.time()-start_time:.2f}s'de hazır.")

            # Bu exchange'i conversation history'ye ekle (follow-up için)
            self.conversation_history.append({"role": "user",      "content": f"INTERVIEWER: {question_text}"})
            self.conversation_history.append({"role": "assistant",  "content": ai_answer_en})
            # History'yi max 8 mesajda (4 exchange) tut — token limitine takılmamak için
            if len(self.conversation_history) > 8:
                self.conversation_history = self.conversation_history[-8:]

            question_tr = self.translator.translate(question_text)

            # İngilizce cevabı hemen göster
            self.new_ai_response.emit(question_text, question_tr, ai_answer_en, "⏳")

            # Türkçeyi arka planda çevir — kullanıcı cümleleri beğenmezse referans olarak kullanır
            ai_answer_tr = self._groq_translate(ai_answer_en)
            self.new_ai_response.emit(question_text, question_tr, ai_answer_en, ai_answer_tr)
            log(f">>> Toplam {time.time()-start_time:.2f}s")

        except Exception as e:
            log(f">>> HATA: {e}")
            if "401" in str(e) or "invalid_api_key" in str(e) or "Authentication" in str(e):
                print(">>> API key geçersiz — .env'den yeni key okunuyor...")
                self._reload_groq_if_needed()
                self.status_msg.emit("⚠️ API key yenilendi, tekrar dene")

    def take_screenshot_and_ask(self):
        """Ctrl+Shift+S ile tetiklenir: ekran görüntüsü al → Groq vision'a gönder → cevabı göster."""
        try:
            log(">>> Screenshot alınıyor...")
            self.ai_thinking.emit()

            # Overlay pencereleri gizle (main thread'den)
            self._sc_ready.clear()
            self.hide_windows.emit()
            self._sc_ready.wait(timeout=1.0)  # main thread gizleyene kadar bekle
            time.sleep(0.1)                   # render için ekstra bekleme

            # macOS screencapture — -x: cursor yok
            # screenshots/ klasörüne timestamp ile kaydet
            sc_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenshots")
            os.makedirs(sc_dir, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            sc_path = os.path.join(sc_dir, f"screenshot_{timestamp}.png")
            subprocess.run(["screencapture", "-x", sc_path], check=True)
            log(f">>> Screenshot kaydedildi: {sc_path}")

            # Pencereleri geri getir
            self.show_windows.emit()

            # Base64 encode
            with open(sc_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")

            log(">>> Screenshot Groq vision'a gönderiliyor...")

            # Vision prompt — sistem tasarımı soruları için optimize
            vision_prompt = (
                "Look at this interview screenshot carefully. "
                "Find the question being asked and give me a spoken answer I can say directly to the interviewer.\n\n"
                "RULES:\n"
                "- Answer as the candidate (use 'I', 'my', 'we')\n"
                "- 60-90 words MAX, one paragraph, no bullet points\n"
                "- Casual natural spoken English: 'Yeah so...', 'Honestly...', 'So basically...'\n"
                "- Cover: core components, key design decisions, trade-offs if it's system design\n"
                "- Be specific with tech names (Redis, PostgreSQL, Kafka, etc.)\n"
                "- NEVER start with 'Great question', 'Certainly', 'Absolutely'"
            )

            response = self.groq_client.chat.completions.create(
                messages=[
                    self.system_message,
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"}
                            },
                            {
                                "type": "text",
                                "text": vision_prompt
                            }
                        ]
                    }
                ],
                model="meta-llama/llama-4-scout-17b-16e-instruct",
                temperature=0.1,
                max_tokens=400,
            )

            ai_answer_en = response.choices[0].message.content.strip()
            log(f">>> Vision cevabı: \"{ai_answer_en[:100]}...\"")

            # AI penceresine gönder ("📸 Screenshot" sorusu olarak)
            question_label = "📸 [Screenshot sorusu]"
            question_tr    = "Ekran görüntüsünden algılanan soru"
            self.new_ai_response.emit(question_label, question_tr, ai_answer_en, "⏳")

            # Türkçe çeviri arka planda
            ai_answer_tr = self._groq_translate(ai_answer_en)
            self.new_ai_response.emit(question_label, question_tr, ai_answer_en, ai_answer_tr)

        except Exception as e:
            log(f">>> Screenshot hatası: {e}")

    def run(self):
        if not os.path.exists("model"):
            self.status_msg.emit("HATA: 'model' klasörü bulunamadı!")
            return

        self.status_msg.emit("Model Yükleniyor...")
        vosk.SetLogLevel(-1)
        model = vosk.Model("model")
        recognizer = vosk.KaldiRecognizer(model, 16000)

        p = pyaudio.PyAudio()
        device_index = None
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if "BlackHole" in info.get('name', ''):
                device_index = i
                break

        self.status_msg.emit("BlackHole dinleniyor..." if device_index is not None else "UYARI: BlackHole bulunamadı!")

        try:
            stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000,
                            input=True, input_device_index=device_index,
                            frames_per_buffer=1024)
            stream.start_stream()
        except Exception as e:
            self.status_msg.emit(f"Ses akışı açılamadı: {e}")
            return

        self.status_msg.emit("⚡ AI Aktif!" if self.groq_client else "⚠️ Groq API Key eksik!")

        last_translate_time  = 0
        last_audio_time      = time.time()
        ai_triggered         = True
        current_partial      = ""

        def translate_full(text):
            try:
                self.new_text.emit(text, self.translator.translate(text))
            except Exception:
                pass

        def translate_partial(text):
            try:
                self.new_partial_translation.emit(text, self.translator.translate(text))
            except Exception:
                pass

        while self.running:
            try:
                data = stream.read(1024, exception_on_overflow=False)

                if recognizer.AcceptWaveform(data):
                    result = json.loads(recognizer.Result())
                    text   = result.get("text", "").strip()
                    if text:
                        log(f">>> Mülakatçı [final]: {text}")
                        self.context_buffer.append(text)
                        if len(self.context_buffer) > 20:
                            self.context_buffer.pop(0)
                        self.executor.submit(translate_full, text)
                        self.partial_text.emit(text)
                        last_audio_time = time.time()
                        ai_triggered    = False
                        current_partial = ""
                else:
                    partial = json.loads(recognizer.PartialResult()).get("partial", "").strip()
                    if partial:
                        # Partial güncellendiyse ve öncekinden farklıysa logla
                        if partial != current_partial and len(partial) > len(current_partial) + 10:
                            log(f">>> Mülakatçı [partial]: {partial}")
                        last_audio_time = time.time()
                        ai_triggered    = False
                        current_partial = partial
                        self.partial_text.emit(partial)
                        if time.time() - last_translate_time > 1.2:
                            last_translate_time = time.time()
                            self.executor.submit(translate_partial, partial)

                # Sessizlik tespiti
                if not ai_triggered and (time.time() - last_audio_time > self.SILENCE_THRESHOLD):
                    ai_triggered = True
                    full_context = " ".join(self.context_buffer) + f" {current_partial}"
                    full_context = full_context.strip()

                    if full_context and self.groq_client:
                        print(f"\n{'='*60}")
                        log(f">>> SORU → AI:\n    \"{full_context}\"")
                        print(f"{'='*60}\n")
                        self.ai_thinking.emit()
                        self.executor.submit(self._ask_ai_task_internal, full_context)
                    elif not full_context:
                        print(">>> Sessizlik — metin yok, AI tetiklenmedi.")
                    elif not self.groq_client:
                        print(">>> Groq client yok!")

                    self.context_buffer = self.context_buffer[-2:]
                    current_partial = ""

            except Exception:
                pass

        stream.stop_stream()
        stream.close()
        p.terminate()
        self.executor.shutdown(wait=False)

    def stop(self):
        self.running = False
        self.wait()


# ── Base Overlay Window ───────────────────────────────────────────────────────
class BaseOverlayWindow(QWidget):
    # Tüm overlay'ların referansı (gizle/göster için)
    _all_windows = []

    def __init__(self, title):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.oldPos = self.pos()
        self.window_title_text = title
        self._opacity = 0.93
        self._font_size = 17  # başlangıç font boyutu
        BaseOverlayWindow._all_windows.append(self)

    def initBaseUI(self):
        self.container = QWidget(self)
        self._apply_container_style()

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.addWidget(self.container)
        self.content_layout = QVBoxLayout(self.container)
        self.content_layout.setContentsMargins(8, 6, 8, 8)
        self.content_layout.setSpacing(6)

        # ── Üst bar ──
        top_bar = QHBoxLayout()
        top_bar.setSpacing(4)

        self.title_lbl = QLabel(self.window_title_text)
        self.title_lbl.setStyleSheet(
            "color: #888; font-family: -apple-system, sans-serif; "
            "font-size: 11px; font-weight: bold; background: transparent; border: none;"
        )

        # Opacity düğmeleri
        for label, delta in [("◑", -0.15), ("●", +0.15)]:
            btn = QPushButton(label)
            btn.setFixedSize(20, 20)
            btn.setStyleSheet(self._icon_btn_style())
            btn.clicked.connect(lambda _, d=delta: self._change_opacity(d))
            top_bar.addWidget(btn) if label == "◑" else None  # ilkini sonra ekle

        close_btn = QPushButton("×")
        close_btn.setFixedSize(24, 24)
        close_btn.setStyleSheet("""
            QPushButton { background: transparent; color: #555; font-size: 18px; border: none; }
            QPushButton:hover { color: #ff4c4c; }
        """)
        close_btn.clicked.connect(self.close)

        top_bar.addWidget(self.title_lbl)
        top_bar.addStretch()
        top_bar.addWidget(close_btn)
        self.content_layout.addLayout(top_bar)

        # ── Keyboard shortcuts ──
        # ⌘H  → tüm pencereleri gizle/göster
        QShortcut(QKeySequence("Ctrl+H"), self).activated.connect(self._toggle_all_windows)
        # ⌘=  → font büyüt
        QShortcut(QKeySequence("Ctrl+="), self).activated.connect(lambda: self._change_font(+2))
        # ⌘-  → font küçült
        QShortcut(QKeySequence("Ctrl+-"), self).activated.connect(lambda: self._change_font(-2))
        # ⌘[  → opacity azalt
        QShortcut(QKeySequence("Ctrl+["), self).activated.connect(lambda: self._change_opacity(-0.15))
        # ⌘]  → opacity artır
        QShortcut(QKeySequence("Ctrl+]"), self).activated.connect(lambda: self._change_opacity(+0.15))
        # Cmd+M → ekran görüntüsü al ve AI'ya sor (System Design için)
        QShortcut(QKeySequence("Meta+M"), self).activated.connect(self._trigger_screenshot)

    def _icon_btn_style(self):
        return "QPushButton { background: transparent; color: #555; font-size: 12px; border: none; } QPushButton:hover { color: #aaa; }"

    def _apply_container_style(self):
        self.container.setStyleSheet(f"""
            QWidget {{
                background-color: rgba(15, 15, 15, {int(self._opacity * 255)});
                border-radius: 12px;
                border: 1px solid #333;
            }}
        """)

    def _change_opacity(self, delta):
        self._opacity = max(0.2, min(1.0, self._opacity + delta))
        self._apply_container_style()

    def _change_font(self, delta):
        self._font_size = max(10, min(32, self._font_size + delta))
        self._on_font_changed()

    def _on_font_changed(self):
        """Alt sınıflar override edebilir."""
        pass

    def _toggle_all_windows(self):
        visible = any(w.isVisible() for w in BaseOverlayWindow._all_windows)
        for w in BaseOverlayWindow._all_windows:
            w.hide() if visible else w.show()

    def _trigger_screenshot(self):
        """Ctrl+Shift+S: screenshot al ve AI'ya sor."""
        if not hasattr(self, '_audio_thread_ref') or not self._audio_thread_ref:
            return
        self._audio_thread_ref.executor.submit(
            self._audio_thread_ref.take_screenshot_and_ask
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.oldPos = event.globalPosition().toPoint()

    def mouseMoveEvent(self, event):
        if event.buttons() == Qt.MouseButton.LeftButton:
            delta = QPoint(event.globalPosition().toPoint() - self.oldPos)
            self.move(self.x() + delta.x(), self.y() + delta.y())
            self.oldPos = event.globalPosition().toPoint()


# ── AI Window ─────────────────────────────────────────────────────────────────
class AIWindow(BaseOverlayWindow):
    def __init__(self):
        super().__init__("🤖 AI SUFLE")
        self.ai_history = []
        self.initUI()

    def initUI(self):
        self.resize(500, 720)
        self.initBaseUI()

        header = QLabel("💡 AI CEVAPLARI")
        header.setStyleSheet(
            "color: #fdcb6e; font-weight: bold; font-size: 13px; background: transparent; border: none;"
        )
        self.content_layout.addWidget(header)

        # Tek kaydırmalı alan — tüm geçmiş + son cevap vurgulu
        self.ai_browser = QTextBrowser()
        self.ai_browser.setStyleSheet(f"""
            QTextBrowser {{
                background-color: rgba(12, 12, 5, 220);
                border: 1px solid #3a3a2a;
                border-radius: 8px;
                padding: 10px;
                color: #ffeaa7;
                font-family: -apple-system, Arial, sans-serif;
                font-size: {self._font_size}px;
            }}
        """)
        self.content_layout.addWidget(self.ai_browser)

        # "AI düşünüyor" satırı (browser'ın altında, küçük)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet(
            "color: #fdcb6e; font-size: 11px; font-style: italic; "
            "background: transparent; border: none;"
        )
        self.content_layout.addWidget(self.lbl_status)

    def _on_font_changed(self):
        self.ai_browser.setStyleSheet(f"""
            QTextBrowser {{
                background-color: rgba(12, 12, 5, 220);
                border: 1px solid #3a3a2a;
                border-radius: 8px;
                padding: 10px;
                color: #ffeaa7;
                font-family: -apple-system, Arial, sans-serif;
                font-size: {self._font_size}px;
            }}
        """)
        self._render_all()

    def show_thinking(self):
        self.lbl_status.setText("⏳ AI düşünüyor...")

    def _render_all(self):
        """Tüm geçmişi yeniden çizer: eskiler soluk+küçük, son cevap büyük+parlak."""
        self.ai_browser.clear()
        for idx, item in enumerate(self.ai_history):
            is_last = (idx == len(self.ai_history) - 1)
            self.ai_browser.append(self._render_item(item, is_last))
        self.ai_browser.verticalScrollBar().setValue(
            self.ai_browser.verticalScrollBar().maximum()
        )

    def _render_item(self, item, is_last: bool) -> str:
        f_eng = item['eng'].replace('\n', '<br>')
        f_tur = item['tur'].replace('\n', '<br>')

        if is_last:
            # ── Son cevap: büyük font, parlak renkler, altın çerçeve ──
            font_q  = 13
            font_en = self._font_size          # büyük (kullanıcının ayarladığı)
            font_tr = self._font_size - 3
            color_q_en = "#81ecec"
            color_q_tr = "#a29bfe"
            color_en   = "#ffeaa7"
            color_tr   = "#fab1a0"
            border     = "2px solid #fdcb6e"
            bg         = "rgba(40, 35, 0, 180)"
            opacity_wrap = ""
        else:
            # ── Eski cevaplar: küçük, soluk ──
            font_q  = 11
            font_en = max(11, self._font_size - 5)
            font_tr = max(10, self._font_size - 7)
            color_q_en = "#3a7a7a"
            color_q_tr = "#4a4a7a"
            color_en   = "#666040"
            color_tr   = "#5a3a38"
            border     = "1px solid #2a2a1a"
            bg         = "rgba(18, 18, 5, 120)"
            opacity_wrap = "opacity: 0.6;"

        q_en = (item['question_en'][:100] + '…') if len(item['question_en']) > 100 else item['question_en']
        q_tr = (item['question_tr'][:100] + '…') if len(item['question_tr']) > 100 else item['question_tr']

        # Türkçe blok — küçük, soluk, "referans" etiketi
        if f_tur and f_tur != "⏳":
            tr_block = (
                f"<div style='margin-top:8px; padding:6px 10px; "
                f"background:rgba(255,255,255,0.03); border-radius:5px;'>"
                f"<span style='color:#555; font-size:10px; letter-spacing:0.5px;'>REFERANS (TR)</span><br>"
                f"<span style='color:#666; font-size:{max(11, font_en - 5)}px; font-style:italic; line-height:1.5;'>"
                f"{f_tur}"
                f"</span>"
                f"</div>"
            )
        elif f_tur == "⏳":
            tr_block = f"<div style='margin-top:6px;'><span style='color:#333; font-size:10px;'>⏳ çevriliyor...</span></div>"
        else:
            tr_block = ""

        return (
            f"<div style='margin-bottom:14px; padding:10px; border:{border}; "
            f"border-radius:8px; background:{bg}; {opacity_wrap}'>"

            # Soru — EN + TR
            f"<div style='padding:4px 7px; background:rgba(255,255,255,0.04); "
            f"border-radius:5px; margin-bottom:10px;'>"
            f"<span style='color:{color_q_en}; font-size:{font_q}px; font-style:italic;'>🎙 {q_en}</span><br>"
            f"<span style='color:{color_q_tr}; font-size:{font_q - 1}px; font-style:italic;'>↳ {q_tr}</span>"
            f"</div>"

            # Cevap EN — büyük, parlak, esas okunacak şey
            f"<div style='padding:8px 12px; border-left:3px solid #fdcb6e;'>"
            f"<span style='color:#fdcb6e; font-size:{font_en - 2}px; font-weight:bold;'>🗣 SEN:</span><br>"
            f"<span style='color:{color_en}; font-size:{font_en}px; line-height:1.7;'>"
            f"{f_eng}"
            f"</span>"
            f"</div>"

            # Türkçe — küçük referans
            + tr_block +
            f"</div>"
        )

    def update_ai_response(self, question_en, question_tr, ai_eng, ai_tur):
        found = False
        for i, item in enumerate(self.ai_history):
            if item['question_en'] == question_en and item['eng'] == ai_eng:
                self.ai_history[i]['tur'] = ai_tur
                found = True
                break
        if not found:
            self.ai_history.append({
                'question_en': question_en,
                'question_tr': question_tr,
                'eng': ai_eng,
                'tur': ai_tur
            })

        self.lbl_status.setText("")
        self._render_all()


# ── Transcript Window ─────────────────────────────────────────────────────────
class TranscriptWindow(BaseOverlayWindow):
    def __init__(self):
        super().__init__("🗣️ MÜLAKATÇI AKIŞI")
        self.initUI()

    def initUI(self):
        self.resize(420, 640)
        self.initBaseUI()

        title = QLabel("📝 CANLI DÖKÜM")
        title.setStyleSheet(
            "color: #74b9ff; font-weight: bold; font-size: 13px; background: transparent; border: none;"
        )
        self.content_layout.addWidget(title)

        self.history_browser = QTextBrowser()
        self.history_browser.setStyleSheet(f"""
            QTextBrowser {{
                background-color: rgba(0, 0, 0, 100);
                border: 1px solid #333;
                border-radius: 8px;
                padding: 10px;
                color: white;
                font-family: -apple-system, Arial, sans-serif;
                font-size: {self._font_size}px;
            }}
        """)
        self.content_layout.addWidget(self.history_browser)

        self.lbl_live_partial = QLabel("Dinleniyor...")
        self.lbl_live_partial.setStyleSheet(
            f"color: #aaaaaa; font-size: {self._font_size - 1}px; font-style: italic; "
            "background: transparent; border: none;"
        )
        self.lbl_live_partial.setWordWrap(True)
        self.content_layout.addWidget(self.lbl_live_partial)

        # ── Test input — manuel soru yazıp Enter'a bas ──
        test_row = QHBoxLayout()
        self.test_input = QLineEdit()
        self.test_input.setPlaceholderText("🧪 Test: soru yaz → Enter")
        self.test_input.setStyleSheet("""
            QLineEdit {
                background: rgba(255,255,255,0.06);
                border: 1px solid #444;
                border-radius: 6px;
                color: #aaa;
                font-size: 12px;
                padding: 5px 8px;
            }
            QLineEdit:focus { border: 1px solid #fdcb6e; color: #fff; }
        """)
        self.test_input.returnPressed.connect(self._on_test_submit)
        test_row.addWidget(self.test_input)

        # 📸 Screenshot butonu
        sc_btn = QPushButton("📸")
        sc_btn.setFixedSize(32, 32)
        sc_btn.setToolTip("Ekran görüntüsü al → AI'ya sor")
        sc_btn.setStyleSheet("""
            QPushButton {
                background: rgba(253,203,110,0.15);
                border: 1px solid #fdcb6e;
                border-radius: 6px;
                color: #fdcb6e;
                font-size: 16px;
            }
            QPushButton:hover { background: rgba(253,203,110,0.3); }
            QPushButton:pressed { background: rgba(253,203,110,0.5); }
        """)
        sc_btn.clicked.connect(self._on_screenshot_click)
        test_row.addWidget(sc_btn)

        self.content_layout.addLayout(test_row)

    def _on_font_changed(self):
        self.history_browser.setStyleSheet(f"""
            QTextBrowser {{
                background-color: rgba(0, 0, 0, 100);
                border: 1px solid #333;
                border-radius: 8px;
                padding: 10px;
                color: white;
                font-family: -apple-system, Arial, sans-serif;
                font-size: {self._font_size}px;
            }}
        """)
        self.lbl_live_partial.setStyleSheet(
            f"color: #aaaaaa; font-size: {self._font_size - 1}px; font-style: italic; "
            "background: transparent; border: none;"
        )

    def update_partial(self, partial):
        self.lbl_live_partial.setText(partial + " ...")

    def update_partial_tr(self, original, translated):
        self.lbl_live_partial.setText(
            f"{original}  <i style='color:#e1b12c;'>({translated})</i>"
        )

    def update_full(self, original, translated):
        self.lbl_live_partial.setText("...")
        html = (
            f"<div style='margin-bottom:10px; border-left:2px solid #555; padding-left:8px;'>"
            f"<span style='color:#eee;'>{original}</span><br>"
            f"<span style='color:#4cd137; font-size:12px;'>{translated}</span>"
            f"</div>"
        )
        self.history_browser.append(html)
        self.history_browser.verticalScrollBar().setValue(
            self.history_browser.verticalScrollBar().maximum()
        )

    def update_status(self, msg):
        self.lbl_live_partial.setText(f"<b>Durum:</b> {msg}")

    def set_audio_thread(self, thread):
        """Test input'un AI'ı tetikleyebilmesi için audio thread referansı."""
        self._audio_thread = thread

    def _on_test_submit(self):
        question = self.test_input.text().strip()
        if not question:
            return
        self.test_input.clear()
        self.update_full(f"[TEST] {question}", "")
        self.lbl_live_partial.setText("⏳ AI düşünüyor...")
        if hasattr(self, '_audio_thread') and self._audio_thread:
            self._audio_thread.ai_thinking.emit()
            self._audio_thread.executor.submit(
                self._audio_thread._ask_ai_task_internal, question
            )

    def _on_screenshot_click(self):
        if hasattr(self, '_audio_thread') and self._audio_thread:
            self._audio_thread.executor.submit(
                self._audio_thread.take_screenshot_and_ask
            )


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app = QApplication(sys.argv)
    screen = app.primaryScreen().geometry()

    audio_thread = AudioThread()

    ai_win    = AIWindow()
    trans_win = TranscriptWindow()

    # Sinyaller
    audio_thread.new_ai_response.connect(ai_win.update_ai_response)
    audio_thread.ai_thinking.connect(ai_win.show_thinking)
    audio_thread.partial_text.connect(trans_win.update_partial)
    audio_thread.new_partial_translation.connect(trans_win.update_partial_tr)
    audio_thread.new_text.connect(trans_win.update_full)
    audio_thread.status_msg.connect(trans_win.update_status)

    # Test input için thread referansı
    trans_win.set_audio_thread(audio_thread)

    # Ctrl+Space (screenshot) için tüm pencerelere thread referansı ver
    for win in [ai_win, trans_win]:
        win._audio_thread_ref = audio_thread

    # Screenshot hide/show sinyalleri — main thread'den çalışır
    def _hide_all_for_sc():
        for w in BaseOverlayWindow._all_windows:
            w.hide()
        audio_thread._sc_ready.set()  # "hazır" sinyali ver

    def _show_all_after_sc():
        for w in BaseOverlayWindow._all_windows:
            w.show()

    audio_thread.hide_windows.connect(_hide_all_for_sc)
    audio_thread.show_windows.connect(_show_all_after_sc)

    # Konumlandırma
    margin = 30
    ai_win.move(margin, screen.height() // 2 - ai_win.height() // 2)
    trans_win.move(
        screen.width() - trans_win.width() - margin,
        screen.height() // 2 - trans_win.height() // 2
    )

    ai_win.show()
    trans_win.show()

    # Screen-capture koruması (AI interview için, PyObjC gerektirir)
    apply_screen_capture_protection()

    audio_thread.start()
    sys.exit(app.exec())
