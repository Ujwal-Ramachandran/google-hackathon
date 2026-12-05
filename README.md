# 🛡️ ScamSlayer05

**An AI Scam Shield for Phone Calls and SMS in Singapore — Built with Gemini & Deployed on Google Cloud Run (`asia-southeast1`).**

- **Live Demo (Phone Screen + Laptop Mic):** https://scamslayer05-110881891276.asia-southeast1.run.app
- **Fake SMS Sender (`/caller` for 2nd device):** https://scamslayer05-110881891276.asia-southeast1.run.app/caller

---

## Why ScamSlayer05?

Singaporeans lost **S$913M to scams in 2025**, driven overwhelmingly by **government-official impersonation phone calls** (fake SPF, MAS, ICA, bank fraud officers) and **phishing SMS** harvesting Singpass and bank OTPs. Elderly victims suffer the highest financial loss per incident because scammers use fear, authority, and urgency in real time before family members can intervene.

**ScamSlayer05** is an interactive concept demo of a future native Android scam-protection feature, rendered inside a phone-shaped screen on a laptop:

1. **Live Call Protection (`/`)**
   - **Laptop Mic = Caller (Scammer / Official / Family)**; **AI = Elderly Recipient ("Me — Auntie Mei")**.
   - Streams live transcripts, runs a fast Stage-1 risk check on every caller line, confirms risky lines with Stage-2 reasoning, and immediately triggers a **pulsing Red Scam Banner + Spoken TTS Voice Warning** when a scam is detected.
2. **Smart Post-Call Intelligence**
   - **Scam Call** → **Scam Report Card** (risk score, red flags, quoted evidence, 1-tap ScamShield `1799` action checklist).
   - **Legitimate Official Call** (e.g., hospital clinic appointment reminder) → **Call Summary & Action Items Checklist**.
   - **Normal Everyday Call** → **Nothing intrusive** (stays out of the user's way).
3. **Parallel SMS Shield (`/caller` → `/`)**
   - Open `/caller` on a second device (or tab) to push simulated SMS messages live to the phone screen.
   - Runs **4 check tiles**: Scam Patterns, Sender Impersonation (`gov.sg` vs spoofed IDs), a **Managed Sandbox Agent** *only* when the SMS contains a link, and a synthesized Final Verdict.

---

## Cheapest-Model-Per-Job Architecture

All model and agent IDs live in one place: [`config.py`](./config.py).

| Job | Model / Agent ID | Why This Model? |
| :--- | :--- | :--- |
| **Live Call Transcription** | `gemini-3.5-transcribe-live` | Low-latency bidirectional WebSocket STT via Gemini Live API with Singapore vocabulary biasing (`Singpass`, `PayNow`, `SPF`, `MAS`, `NRIC`, `1799`). |
| **Line Risk Check, Persona & SMS Scans** | `gemini-3.5-flash-lite` | Ultra-fast, lowest-cost model for per-line Stage-1 screening, Auntie Mei's replies, and parallel SMS pattern + impersonation tiles. |
| **Confirm Risky Caller Lines Only** | `gemini-3.8-flash` | Invoked **only** when `gemini-3.5-flash-lite` flags a caller line as `suspicious` or `high_risk`. Skipped on safe lines. |
| **Spoken Scam Warning** | `gemini-3.8-flash-lite-tts` | Fast 24 kHz WAV speech synthesis (`Kore` voice with urgent protective styling) played aloud when a scam call is confirmed. |
| **SMS Link Inspection (Conditional)** | `antigravity-preview-09-2026` | Managed Antigravity sandbox agent (`/v1beta/interactions`, `environment="remote"`) invoked **only** when an SMS contains a URL; skipped otherwise. |
| **Final Verdicts & Post-Call Cards** | `gemini-4-carbon` *(configurable via `MODEL_ARGON` / `MODEL_VERDICT`)* | Frontier reasoning synthesis for final SMS verdicts, Scam Report Cards, and Official Call Action-Item Summaries (includes automatic fallback if `gemini-4-argon` is specified on newer API projects). |

---

## Security & Credit Protection

- **API Key Never in Browser:** `GEMINI_API_KEY` stays strictly server-side (loaded from **Google Cloud Secret Manager** in production or `.env` locally).
- **`MOCK_MODE` Badge Always Visible:** Clearly displayed on both the presenter panel and the phone screen (`MOCK MODE` vs `LIVE GEMINI API`).
- **`DEMO_PIN` Guard:** Without a valid `DEMO_PIN`, public visitors automatically run in zero-cost `MOCK_MODE` so strangers on the public URL cannot spend API credits.

---

## Local Setup & Testing

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Edit .env and set GEMINI_API_KEY, GOOGLE_CLOUD_PROJECT, and DEMO_PIN

# 3. Start FastAPI server
uvicorn main:app --reload --port 8080
```

- **Phone Screen + Presenter Controls:** `http://localhost:8080/`
- **Fake SMS Sender Simulator:** `http://localhost:8080/caller`

---

## Deploy to Google Cloud Run (`asia-southeast1`)

```bash
# 1. Store secrets in Secret Manager (run once)
printf "%s" "$GEMINI_API_KEY" | gcloud secrets create GEMINI_API_KEY --data-file=-
printf "%s" "$DEMO_PIN" | gcloud secrets create DEMO_PIN --data-file=-

# 2. Deploy single-container service to Singapore (asia-southeast1)
gcloud run deploy scamslayer05 \
  --source . \
  --region asia-southeast1 \
  --allow-unauthenticated \
  --max-instances 1 \
  --session-affinity \
  --set-env-vars "MOCK_MODE=false,GOOGLE_CLOUD_PROJECT=$(gcloud config get-value project)" \
  --set-secrets "GEMINI_API_KEY=GEMINI_API_KEY:latest,DEMO_PIN=DEMO_PIN:latest"
```

---

## License

Released under the [MIT License](./LICENSE).
