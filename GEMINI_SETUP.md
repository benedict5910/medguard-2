# Configuring the Gemini API key (local only)

The key stays on your machine. It is read by the server from the environment or from a
git-ignored `.env` file. It is never sent to the browser, logged, or committed.

## 1. Create a key

1. Open https://aistudio.google.com/apikey and sign in with your Google account.
2. Click **Create API key**. Use a project **without billing enabled** if you want a guaranteed
   $0 cost: on the free tier, requests over the rate limit are refused, not charged.
3. Copy the key.

Free-tier note: Google's pricing page states that free-tier prompts and responses may be used to
improve Google's products. Do not send identifiable patient information or images. The app
sends images only after you tick the consent box, and it strips image metadata first.

## 2. Put it in `.env`

In PowerShell, from the project folder:

```powershell
cd E:\medguard2
Copy-Item .env.example .env
notepad .env
```

Set the line `GEMINI_API_KEY=` to your key (no quotes, no spaces) and save. `.env` is listed in
`.gitignore`; you can confirm with:

```powershell
git check-ignore -v .env
```

Optional lines in `.env`:

```
MEDGUARD_LLM_MODEL=gemini-3.5-flash-lite     # any model id your key can use (see AI Studio)
MEDGUARD_MAX_OUTPUT_TOKENS=1024
```

## 3. Restart the app

```powershell
powershell -ExecutionPolicy Bypass -File .\start_app.ps1
```

The header pill should change from **"LLM: no API key"** to **"LLM: gemini-…"**. Check without
the UI:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/llm/status
```

The response reports `configured: true`; the key itself is never returned.

## 4. If something fails

The chat shows the error code from the provider:

| Code | Meaning / fix |
|---|---|
| `missing_credentials` | `.env` not found or the variable is empty; restart after editing |
| `auth_error` | the key was rejected (typo, revoked, API not enabled for the project) |
| `bad_request` "model … not found" | set `MEDGUARD_LLM_MODEL` to a model id listed in AI Studio |
| `rate_limited` | free-tier per-minute or per-day quota reached; wait and retry |
| `timeout` / `provider_unavailable` | network or provider issue; the gate analysis is still shown |

## 5. Comparative evaluation (model calls)

`scripts/11_compare_downstream.py` without flags runs only the offline gate-level evaluation and
writes a token and cost estimate to `results/comparison/summary.json`. The batch that calls the
model is run only after you approve it:

```powershell
.venv\Scripts\python scripts\11_compare_downstream.py --execute --limit 6   # smoke test, ~15 calls
.venv\Scripts\python scripts\11_compare_downstream.py --execute --rpm 8     # full run, throttled
```
