# Nagrania sonochem

Repozytorium zawiera skrypty do podgladu nagran sonochemicznych, recznego ustawiania maski rurki/wylotu oraz analizy zmian jasnosci w klatkach wideo.

Surowe pliki wideo sa duze i nie sa wersjonowane w git. W repo zostaja male materialy podgladowe:

- `preview/*.png` - klatki `first`, `middle`, `late` oraz contact sheet.
- `preview/compressed_mp4/*.mp4` - krotkie skompresowane klipy do sprawdzenia, czy nagrania wygladaja poprawnie.
- `results/manual_masks/` - zapisane maski i overlaye z edytora Streamlit.

## Instalacja

Wymagany jest Python 3.10+ oraz systemowy `ffmpeg`/`ffprobe`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Sprawdzenie zaleznosci systemowych:

```bash
ffmpeg -version
ffprobe -version
```

## Edytor maski

Najwygodniejsza wersja uzywa elipsy:

```bash
streamlit run scripts/ellipse_mask_editor_app.py
```

Alternatywnie mozna rysowac wielokat:

```bash
streamlit run scripts/mask_editor_app.py
```

Maski zapisuja sie w `results/manual_masks/manual_masks.json` oraz jako pliki PNG. Skrypty uzywaja sciezek wzglednych do katalogu repozytorium, wiec powinny dzialac po sklonowaniu na innym komputerze.

## Sprawdzenie MP4

Domyslnie sprawdzane sa male klipy z `preview/compressed_mp4`:

```bash
python scripts/check_videos.py
```

Mozna tez podac dowolny plik albo katalog:

```bash
python scripts/check_videos.py raw "raw/nagrania sonochem/temp-06032025160801.mp4"
```

Skrypt wypisuje kodek, format pikseli, rozdzielczosc, FPS, czas trwania i rozmiar. To szybki test, czy pliki sa czytelne przez `ffprobe` i nadaja sie do podgladu.

## Tworzenie malych klipow preview

Jesli na komputerze sa dostepne surowe pliki w `raw/nagrania sonochem/*.mp4`, male klipy do GitHuba mozna odtworzyc tak:

```bash
python scripts/compress_preview_videos.py
```

Najwazniejsze opcje:

```bash
python scripts/compress_preview_videos.py --seconds 8 --height 960 --fps 15 --crf 30 --overwrite
```

## Dane pelne

Do pelnej analizy nalezy skopiowac oryginalne filmy do jednego z katalogow uzywanych przez skrypty:

- `raw/nagrania sonochem/*.mp4` dla generowania podgladow,
- `mp4/*.mp4` dla skryptow analitycznych pracujacych na pelnych plikach.

Te katalogi sa ignorowane przez git, zeby przypadkiem nie wypchnac wielogigabajtowych nagran.

## Typowy workflow

1. Sklonuj repo i zainstaluj zaleznosci.
2. Otworz `streamlit run scripts/ellipse_mask_editor_app.py`.
3. Sprawdz lub popraw maski na klatkach `preview/*_middle.png`.
4. Uruchom `python scripts/check_videos.py`, zeby potwierdzic, ze klipy preview sa poprawne.
5. Jesli masz pelne dane, skopiuj je do `mp4/` i uruchom odpowiedni skrypt z `scripts/analyze_*.py`.
