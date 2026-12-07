# Praktikum_NN

Praktikumsaufgabe zu Neuronalen Netzen.

## 1. Hinweise

- Die Abhängigkeiten in der `requirements.txt` sind auf **Python 3.13.9** abgestimmt.
- Falls bei der Installation der Pakete Probleme auftreten, stelle sicher, dass Python 3.13.9 installiert und für die virtuelle Umgebung verwendet wird.
- Achte darauf, dass die virtuelle Umgebung vor der Installation der Pakete aktiviert ist.
- Abhängig von der Systemkonfiguration und den gesetzten Umgebungsvariablen kann es unter Windows erforderlich sein, statt python den Befehl py zu verwenden.
```powershell
python --version   
```
oder
```powershell
py --version   
```

## 2. Installation
### 2.1 Python-Version prüfen

Prüfe deine Python-Version mit:

**Windows:**
```powershell
python --version
```

**Linux/macOS:**
```bash
python3 --version
```

Bei anderen Python-Versionen kann es zu Problemen bei der Installation kommen.
Sollte dies der Fall sein, installiere die vorgegeben Version (Python 3.13.9).

Die Installationsdateien findest du auf der offiziellen Python-Webseite:

[Python 3.13.9 herunterladen](https://www.python.org/downloads/release/python-3139/)

### 2.2 Projektverzeichnis anlegen

Erstelle ein Verzeichnis, in dem du den späteren Code ablegen möchtest. Öffne anschließend ein Terminal und wechsle in das Projektverzeichnis:

```bash
cd mein-projekt
```

### 2.3 Virtuelle Umgebung erstellen

Erstelle eine virtuelle Umgebung im Projektverzeichnis.
In diesem Beispiel entspricht der Name deiner Umgebung <.venv>.
Du kannst allerdings jeden beliebigen Namen wählen. 

**Windows:**
```powershell
python -m venv .venv
```

**Linux/macOS:**
```bash
python3.13 -m venv .venv
```

### 2.4 Virtuelle Umgebung aktivieren

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
.venv\Scripts\activate.bat
```

**Linux/macOS:**
```bash
source .venv/bin/activate
```

Nach erfolgreicher Aktivierung erscheint `(.venv)` am Anfang der Terminalzeile.

### 2.5 Abhängigkeiten installieren

Aktualisiere zunächst pip:

```bash
python -m pip install --upgrade pip
```

Installiere anschließend alle benötigten Pakete aus der `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

### 2.6 Installation überprüfen

Überprüfe abschließend, ob alle installierten Pakete kompatible Abhängigkeiten besitzen:

```bash
python -m pip check
```

Bei erfolgreicher Installation erscheint folgende Meldung:

```text
No broken requirements found.
```

## 3. Virtuelle Umgebung deaktivieren

Nach Abschluss der Arbeit kannst du die virtuelle Umgebung mit folgendem Befehl deaktivieren:

```bash
deactivate
```
