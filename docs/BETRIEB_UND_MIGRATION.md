# Betrieb und Migration

## Start

Python 3.11, im Projektordner:

```bash
python -m pip install -r requirements.txt
python run_api.py
```

Danach <http://127.0.0.1:8000/app/> öffnen. Die Anwendung hat keine Anmeldung und ist deshalb nur
auf diesem Rechner erreichbar. Eine vorhandene `.env` hat Vorrang: Steht dort `API_HOST=0.0.0.0`
oder `DEVICE=cuda`, bitte auf `127.0.0.1` und `cpu` ändern.

## Testfall im Browser

1. Suchlauf mit „Beispielangebote unverändert“ starten: 4 neue Angebote, alle mit „Marktwert offen“.
2. Noch einmal starten: 4 unverändert, keine doppelten Einträge.
3. Szenario „Preisänderung“: Die Landschaft kostet 320 € statt 450 € (−130 €, −28,9 %).
   „Preisverlauf“ zeigt beide Preise mit Zeitangabe.
4. „Zur Prüfung vormerken“ öffnen, Notiz und bei Bedarf ein Datum eintragen.
5. Szenario „Ausfall“: Der Lauf meldet „Abruf fehlgeschlagen“. Angebote, Preise und Vormerkung bleiben.
6. Unter „Bild analysieren“ ein Foto hochladen und beide Berichte erstellen.

## Datenbank

Beim ersten Start mit einer Datenbank des alten Stands passiert Folgendes automatisch:

1. Eine geprüfte Kopie entsteht daneben, zum Beispiel `gemäldeagent.vor-v1-20261223_170000_000000.db`.
2. Die Erweiterung läuft als ein Vorgang. Bei einem Fehler bleibt die Datenbank unverändert.
3. Alte Preise werden als erste Beobachtung übernommen. Angebote aus `mock_marketplace` und
   `mock_auction` gelten als Beispieldaten, alle anderen als „Herkunft ungeklärt“.

**Rückweg:** Anwendung beenden, die aktuelle Datei umbenennen, die Kopie unter dem ursprünglichen
Namen ablegen und den alten Programmstand starten. Später erfasste Daten fehlen in der Kopie.

Ein alter Künstlerindex ohne Herkunftsnachweis kann Zufallsvektoren enthalten. Er wird beim ersten
Lauf mit KI-Modell in `artist_embeddings.ungeprueft-….faiss` umbenannt und neu aufgebaut.

## Tests

```bash
python -m pytest backend/tests -m "not slow"
python -m pytest backend/tests -m slow
```

Der erste Aufruf braucht kein KI-Modell. Der zweite prüft das echte Modell und wird ohne Modell als
„übersprungen“ gemeldet, nicht als bestanden.

## Grenzen

- Es ist keine echte Quelle angeschlossen. Die Bildadressen der Beispielangebote führen ins Leere.
- Angebote aus dem Suchlauf werden nicht per Bild analysiert. Die Werkart stammt von der Quelle.
- Der Marktwert bleibt offen, bis belegte Verkäufe vorliegen: ein Datensatz zählt nur mit
  `"data_origin": "documented"` und `source_url`. Die Mindestzahl 3 (`VALUATION_MIN_COMPARABLES`)
  ist ein vorläufiger Wert.
- Der Künstlervergleich nutzt Textprofile, keine Referenzwerke. Die Signatur wird nicht geprüft.
- E-Mail und Telegram sind nicht umgesetzt. Alarme bleiben deshalb als nicht zugestellt stehen.
- Ein Wiedervorlagedatum wird angezeigt, löst aber keine Erinnerung aus.
