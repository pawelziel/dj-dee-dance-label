# 🎵 @DjDeeDance — Autonomiczna Wytwórnia Muzyczna AI (100% Free)

W pełni automatyczny pipeline działający w chmurze **4 razy na dobę** (GitHub Actions: `00:15`, `06:15`, `12:15`, `18:15 UTC`) bez konieczności nadzoru.

Każde uruchomienie:
1. **Planuje utwór i słowa** (Google **Gemini API Free Tier** — `gemini-3.5-flash-lite` / fallback `gemini-3.8-flash`): tytuł, podgatunek Dance/EDM, BPM **130–150**, tonacja, zwrotki/refren/drop, opis SEO, tagi, paleta kolorów i scenopis teledysku.
2. **Generuje muzykę Dance/EDM (130–150 BPM)** w trybie hybrydowym:
   - `custom` — opcjonalny własny endpoint HTTP (np. lokalny / Kaggle ACE-Step 1.5),
   - `acestep` — darmowy Hugging Face Space **`ACE-Music/Ace-Step-v1.5`** (z wokalem + timestampami LRC),
   - `diffrhythm` — darmowy Hugging Face Space **`ASLP-lab/DiffRhythm`** (z wokalem),
   - `procedural` — wbudowany stereofoniczny syntezator EDM 130–150 BPM (kick 4/4, sidechain bass, supersaw, clap/hi-hat, drop, riser, ping-pong delay, mastering -1 dBFS) jako 100% niezawodny fallback na CPU.
3. **Generuje teledysk i miniaturę** dopasowane do słów i nastroju:
   - Darmowy **Cloudflare Workers AI** (`@cf/black-forest-labs/flux-1-schnell`, **10 000 neuronów/dzień za darmo** ≈ 150–200 klatek), z proceduralnym neonowym fallbackiem klubowym.
   - **FFmpeg + Pillow**: płynny montaż z crossfade, ruch kamery Ken Burns, **pulsowanie do bitu (kick/bass)**, 40-pasmowy wizualizator spektrum, synchronizowane **napisy karaoke**, intro z tytułem i czyste 3,5-sekundowe wyciszenie na końcu.
4. **Publikuje na kanale [`@DjDeeDance`](https://www.youtube.com/@DjDeeDance)** przez oficjalne **YouTube Data API v3**:
   - ustawia tytuł (`snippet.title`), opis, tagi, kategorię `10` (Music) i niestandardową miniaturę,
   - `status.selfDeclaredMadeForKids = false` (**nie przeznaczony dla dzieci**),
   - `status.containsSyntheticMedia = true` (**treść wygenerowana przy pomocy AI**),
   - ekran końcowy pominięty zgodnie z konfiguracją (brak publicznego endpointu w YouTube Data API v3).
5. **Zapisuje historię** w `state/history.json`, dzięki czemu tytuły i podgatunki nie powtarzają się między wydaniami.

> **Dlaczego nie wyłącznie API Google?** W grudniu 2026 r. Gemini API oferuje darmowy tier dla modeli tekstowych, ale **nie posiada** darmowego API dla Lyria (muzyka) ani Veo/Imagen (wideo/obrazy). Eksperymentalny `lyria-realtime-exp` został wyłączony 15.12.2026. Dlatego projekt preferuje darmowe usługi Google tam, gdzie istnieją (Gemini + YouTube Data API v3), a brakujące warstwy uzupełnia darmowymi open-source'owymi alternatywami.

---

## ⚙️ Jednorazowa konfiguracja (ok. 10 minut)

Dodaj poniższe sekrety w repozytorium GitHub: **Settings → Secrets and variables → Actions → New repository secret**.

### 1. `GEMINI_API_KEY` (wymagany do słów/metadanych — za darmo)
1. Wejdź na [Google AI Studio](https://aistudio.google.com/apikey).
2. Kliknij **Create API key** (wybierz projekt **bez** podpiętej karty/billingu, aby pozostać na Free Tier).
3. Zapisz klucz jako sekret `GEMINI_API_KEY`.

### 2. `CLOUDFLARE_ACCOUNT_ID` oraz `CLOUDFLARE_API_TOKEN` (teledyski AI FLUX.1 — za darmo)
1. Załóż darmowe konto na [Cloudflare](https://dash.cloudflare.com/) (bez karty kredytowej).
2. W panelu **Workers & Pages / Workers AI** skopiuj swój **Account ID** (`CLOUDFLARE_ACCOUNT_ID`).
3. Wejdź w **My Profile → API Tokens → Create Token** z uprawnieniem **Workers AI: Read / Edit** i zapisz jako `CLOUDFLARE_API_TOKEN`.

### 3. `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, `YOUTUBE_REFRESH_TOKEN` (upload na `@DjDeeDance` — za darmo)
1. Wejdź do [Google Cloud Console](https://console.cloud.google.com/), utwórz projekt i włącz **YouTube Data API v3**.
2. Skonfiguruj **OAuth consent screen** (External → dodaj swój adres e-mail konta YouTube jako **Test user**).
   - *Ważne:* jeśli aplikacja jest w trybie **Testing**, token odświeżania wygasa po 7 dniach — aby działała w pełni autonomicznie bez nadzoru, kliknij **Publish App** (nie wymaga płatnej weryfikacji dla własnego użytku z limitem 4 uploadów/dobę!).
   - W 2026 r. niezweryfikowane projekty API **nie** mają już blokady prywatności — uploady mogą być od razu `public` (domyślna quota: 100 uploadów/dzień).
3. W **Credentials → Create Credentials → OAuth client ID** wybierz typ **Desktop app** i pobierz plik JSON jako `client_secret.json`.
4. Na swoim komputerze uruchom jednorazowo:
   ```bash
   pip install google-auth-oauthlib
   python scripts/get_youtube_token.py client_secret.json
   ```
5. Zaloguj się kontem będącym właścicielem **@DjDeeDance**, zaakceptuj dostęp i skopiuj wygenerowane `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET` oraz `YOUTUBE_REFRESH_TOKEN` do GitHub Secrets.

### 4. `HF_TOKEN` *(opcjonalny, darmowy)*
Darmowy token z [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) zwiększa stabilność kolejek ZeroGPU dla `ACE-Music/Ace-Step-v1.5` i `ASLP-lab/DiffRhythm`.

### 5. `CUSTOM_MUSIC_API_URL` *(opcjonalny)*
Jeśli uruchomisz własny serwer ACE-Step 1.5 (np. na Kaggle/domowym GPU), wpisz jego URL (POST JSON z `prompt`, `lyrics`, `bpm`, `key_signature`, `duration`). Pipeline użyje go jako priorytet #1.

---

## 🧪 Testowanie przed włączeniem harmonogramu

1. Wejdź w zakładkę **Actions → Autonomous Dance/EDM Label (4x daily) → Run workflow**.
2. Zostaw `dry_run = true` i kliknij **Run workflow**.
3. Po zakończeniu pobierz artefakt `release-<run_id>` (zawiera `music_video.mp4`, `thumbnail.jpg`, `blueprint.json` i `report.json`) oraz sprawdź podsumowanie w Job Summary.
4. Jeśli wszystko wygląda świetnie — harmonogram uruchomi się automatycznie 4× dziennie (`00:15`, `06:15`, `12:15`, `18:15 UTC`) i opublikuje filmy na `@DjDeeDance`!

## 💻 Uruchomienie lokalne

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # uzupełnij klucze (lub zostaw puste do testu fallbacków)

# Szybki lokalny test (bez uploadu)
python -m src.main --dry-run --duration 30 --providers procedural

# Testy automatyczne
pytest -q
```

## ✏️ Edycja promptów

Wszystkie prompty (szablon dla Gemini, podgatunki, tonacje, palety kolorów, dopisek stylu dla FLUX.1 oraz szablony fallbackowe) znajdują się w pliku [`config/prompts.yaml`](config/prompts.yaml). Możesz go edytować bezpośrednio na GitHubie — bez zmian w kodzie Pythona.

Aby użyć innego pliku promptów, ustaw zmienną środowiskową / GitHub Variable `PROMPTS_FILE` (domyślnie `config/prompts.yaml`).

## 📁 Struktura projektu

- `config/prompts.yaml` — zewnętrzna konfiguracja wszystkich promptów, szablonów, stylów, tonacji i palet
- `src/prompts.py` — loader, walidacja i bezpieczne podstawianie placeholderów dla `config/prompts.yaml`
- `src/lyrics_planner.py` — Gemini Free Tier planner (słowa, styl, BPM 130–150, scenopis FLUX)
- `src/music_generator.py` — hybrydowy generator audio (`custom` → `ACE-Step 1.5` → `DiffRhythm` → `procedural EDM`)
- `src/audio_analysis.py` — analiza energii basu, spektrum FFT oraz synchronizacja LRC
- `src/visual_generator.py` — Cloudflare Workers AI FLUX.1 [schnell] + neonowy fallback proceduralny
- `src/video_renderer.py` — streamingowy renderer FFmpeg + Pillow (beat-reactive zoom, spektrum, karaoke, miniatura)
- `src/youtube_uploader.py` — YouTube Data API v3 (`selfDeclaredMadeForKids=False`, `containsSyntheticMedia=True`)
- `src/state.py` — deduplikacja historii wydań (`state/history.json`)
- `.github/workflows/generate_and_publish.yml` — automatyczny harmonogram 4×/dobę
