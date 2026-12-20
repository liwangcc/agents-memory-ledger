# lib_28

## 事实
a1: Das Backend ist in Kotlin geschrieben und läuft mit Spring Boot.
    关键词: Backend, Serverseite, Programmiersprache, Framework, Dienst, JVM
a2: Das Frontend ist in TypeScript geschrieben und nutzt Vue 3.
    关键词: Oberfläche, Frontend, Web-Client, UI-Framework, Browser-App, Client-Code
a3: Datenbankänderungen laufen ausschließlich über Migrationsskripte, die Jonas prüft. Manuelle Änderungen in der Produktionsdatenbank sind verboten. Jede Migration braucht ein Rückrollskript und muss zuerst in der Staging-Umgebung laufen. Große Tabellenänderungen finden nur nachts zwischen zwei und vier Uhr statt.
    关键词: Datenbank, Schema, Migration, Produktionsdaten, Tabellen, Änderungen
a4: Häufige Leseabfragen werden standardmäßig zehn Minuten im Cache gehalten.
    关键词: Cache, Abfragen, Performance, Zwischenspeicher, Lesezugriffe, Caching
a5: Die Volltextsuche läuft über eine eigene Suchmaschine, LIKE-Abfragen sind für die Suche verboten.
    关键词: Suche, Volltext, Suchfunktion, Filter, Suchbegriff, Suchindex
a6: Deployments laufen in Containern auf einem Cluster, jede neue Version startet zuerst als Canary.
    关键词: Deployment, Container, Cluster, Rollout, Release-Weg, Infrastruktur
a7: Produktionsreleases erfolgen dienstags und donnerstags zwischen zehn und zwölf Uhr, freitags nie. Ein Canary erhält fünf Prozent des Traffics für dreißig Minuten, bevor der Rollout vollständig wird. Hotfixes dürfen das Zeitfenster mit Jonas' Freigabe und einer schriftlichen Notiz verlassen. Steigt die Fehlerquote während des Rollouts über null Komma eins Prozent, wird automatisch zurückgerollt.
    关键词: Release-Fenster, Auslieferung, Hotfix, Rollback, Veröffentlichung, Deployplan
a8: Branches sind kurzlebig und heißen nach der Ticketnummer mit dem Präfix feature/.
    关键词: Branch, Git-Branch, Ticket, Branchname, Namenskonvention, Entwicklungszweig
a9: Jeder Pull Request braucht zwei Freigaben, und der Autor darf seine Änderung nicht selbst mergen. Änderungen an Abrechnung oder Authentifizierung benötigen zusätzlich die Freigabe von Jonas. Reviewer antworten innerhalb eines Werktags, liegende Pull Requests bekommen eine Erinnerung. Reine Dokumentationsänderungen dürfen mit einer Freigabe gemergt werden.
    关键词: Code-Review, Freigabe, Merge, Pull Request, Reviewer, Review-Regeln
a10: Die Unit-Test-Abdeckung muss für jeden Dienst mindestens achtzig Prozent betragen.
    关键词: Testabdeckung, Coverage, Unit-Tests, Qualitätsschwelle, Testquote, Teststandard
a11: Kerstin verantwortet die Qualitätssicherung und die End-to-End-Tests.
    关键词: QA, Qualitätssicherung, Testverantwortung, E2E, Testteam, Testleitung
a12: Logs werden als JSON geschrieben und enthalten in jeder Zeile eine Trace-ID.
    关键词: Logging, Logformat, Protokoll, Tracing, Beobachtbarkeit, Logzeilen
a13: Fehler werden an Sentry gemeldet; tritt derselbe Fehler mehr als fünfzigmal pro Stunde auf, wird ein Incident-Ticket eröffnet. Logs dürfen nie E-Mail-Adressen oder Kartennummern enthalten und müssen die Maskierungsfunktion nutzen. Während einer Analyse darf das Log-Level auf DEBUG gesetzt werden, es muss aber innerhalb einer Stunde zurückgesetzt werden. Fehlermeldungen an Clients verwenden die dokumentierten stabilen Fehlercodes.
    关键词: Fehlerüberwachung, Alarm, Ausnahmen, Maskierung, Debugging, Fehlerbehandlung
a14: Öffentliche Schnittstellen sind REST mit JSON, interne Aufrufe laufen über gRPC.
    关键词: Schnittstelle, API, interne Aufrufe, Protokoll, Endpunkte, Kommunikation
a15: Jonas ist der technische Leiter und trifft die Architekturentscheidungen.
    关键词: Teamleitung, Entscheidungen, Verantwortung, Lead, Chef, Zuständigkeit
a16: Yusuf koordiniert den Bereitschaftsdienst und arbeitet vor allem vormittags.
    关键词: DevOps, Bereitschaft, Erreichbarkeit, Infrastruktur, Koordination, Arbeitszeit
a17: Die Änderungen am Designsystem prüft die Frontend-Leitung, Sabine Roth.
    关键词: Designsystem, UI-Review, Frontend-Leitung, Oberflächenprüfung, Designfragen, Design
a18: Der Bereitschaftsdienst wechselt wöchentlich, und die erste Ebene hat fünfzehn Minuten Zeit, eine Meldung zu bestätigen, bevor sie an die zweite Ebene eskaliert. Übergaben finden montags morgens mit einer schriftlichen Liste offener Punkte statt. Jede nächtliche Alarmierung muss im Bereitschaftsprotokoll stehen. Wer eine ganze Woche Bereitschaft hatte, bekommt den folgenden Montag frei.
    关键词: Bereitschaft, Alarmierung, Eskalation, Rotation, Übergabe, Nachtdienst
a19: Die API-Dokumentation wird aus der OpenAPI-Spezifikation erzeugt und unter /docs veröffentlicht.
    关键词: API-Doku, Schnittstellendoku, Referenz, Spezifikation, Dokumentationsseite, automatisch
a20: Geheimnisse werden in einem verwalteten Tresor gespeichert; Zugangsdaten dürfen niemals ins Repository, auch nicht in Testdateien. Jeder Dienst erhält ein eigenes, eingeschränktes Token, das alle neunzig Tage erneuert wird. Bei einem Leak rotiert der Bereitschaftsingenieur das Geheimnis innerhalb einer Stunde und meldet es im Sicherheitskanal. Die lokale Entwicklung nutzt eine Beispieldatei mit Platzhaltern.
    关键词: Secrets, Zugangsdaten, Schlüssel, Konfiguration, Umgebungsvariablen, Credentials
a21: Abhängigkeiten werden einmal im Monat gesammelt aktualisiert, die Pull Requests dafür kommen vom Bot.
    关键词: Abhängigkeiten, Paket-Updates, Bibliotheken, Versionen, Bot, Update-Rhythmus
a22: Ratenlimits liegen bei dreihundert Anfragen pro Minute und API-Schlüssel, Clients müssen bei Antworten mit Status 429 exponentiell warten. Die Regeln stehen in der Gateway-Konfiguration, Änderungen brauchen zwei Freigaben. Vor einem großen Launch hebt das Team die Limits eine Woche vorher an und informiert Yusuf. Interne Dienstkonten sind ausgenommen, senden aber trotzdem Metriken.
    关键词: Limit, Drosselung, Anfragen, Gateway, Wiederholung, Lastspitze
a23: Der Health-Check-Endpunkt ist unter /healthz erreichbar und wird von den Kubernetes-Probes genutzt.
    关键词: Health-Check, Lebendigkeit, Readiness, Probe, Dienststatus, Heartbeat
a24: Jeder neue Dienst braucht ein Design-Dokument, das Jonas und Yusuf prüfen, bevor ein Repository angelegt wird. Das Dokument enthält API-Skizzen, Datenmodelle und das Verhalten bei Fehlern. Neue Mitarbeitende dürfen in der ersten Woche nicht direkt in den Hauptzweig pushen und reichen Änderungen über einen Feature-Branch für ihren Mentor ein.
    关键词: Design-Dokument, neuer Dienst, RFC, Projektstart, Onboarding, technischer Entwurf

## 消息（已打乱）
m01: Wie viele Anfragen pro Minute erlaubt das Gateway?
m02: Wann ist das nächste Teamfest?
m03: Wie lange bleiben Abfragen im Cache?
m04: Welchen Kaffee trinkt Jonas am liebsten?
m05: Morgen, Yusuf.
m06: Mag Sabine Roth Rust?
m07: Wie viele Entwickler arbeiten im Team?
m08: Trag den neuen API-Schlüssel in die Konfiguration des Workers ein.
m09: Schreib eine Migration, die eine Spalte in die Accounts-Tabelle einfügt.
m10: Was haben wir letzten Monat für Cloud-Hosting bezahlt?
m11: Wo steht die API-Dokumentation?
m12: Ein Kunde wird ständig ausgebremst, was ist die Regel?
m13: Ich wurde nachts alarmiert, wie lange habe ich Zeit zu bestätigen?
m14: Die Suche im Shop ist träge, worauf sollte ich aufbauen?
m15: Wie laufen Datenbankänderungen ab, und wie gehen wir mit Geheimnissen um?
m16: Richte eine Health-Probe für den Billing-Worker ein.
m17: Wer leitet die QA?
m18: Welche Programmiersprache hat das Backend?
m19: Alles klar, ich kümmere mich.
m20: In welcher Region liegt die Datenbank?
m21: Wie viele Freigaben braucht ein Pull Request?
m22: Wie lautet der Health-Check-Pfad?
m23: Braucht ein neuer Dienst ein Design-Dokument, und brauchen PRs Freigaben?
m24: Womit ist das Frontend geschrieben?
m25: Welches Logformat nutzen wir, und welches Tool für Fehler?
m26: Wie viel Testabdeckung brauchen wir?
m27: Danke, klingt gut.
m28: Lege einen Feature-Branch für Ticket ENG-412 an.
m29: Hey Jonas!
m30: Schreib einen neuen öffentlichen Endpunkt für die Rechnungsliste.
m31: Schönes Wochenende, bis Montag!
m32: Plane den Rollout eines neuen Dashboards.
m33: Sabine, das neue Designsystem sieht richtig gut aus.
m34: Mein neuer Dienst braucht ein Repository. Was muss ich zuerst tun?
m35: Wer ist technischer Leiter, und wer koordiniert den Bereitschaftsdienst?
m36: Wann gehen Produktionsreleases raus?
