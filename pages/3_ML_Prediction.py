import folium
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.tree import DecisionTreeClassifier
from streamlit_folium import st_folium

st.title("Machine Learning")

FEATURES = ["lng", "lat", "temp_max_mittel", "niederschlag_summe", "hitzetage",
            "kalenderwoche", "vorwoche", "baumalter",
            "gattung_Ahorn", "gattung_Eiche", "gattung_Ginkgo", "gattung_Gleditschie",
            "gattung_Linde", "gattung_Pappel", "gattung_Rosskastanie",
            "gattung_Sonstige", "gattung_Weißdorn"]
GATTUNG_SPALTEN = [f for f in FEATURES if f.startswith("gattung_")]
TARGET = "gegossen_woche"
BASEMAP_URL = ("https://sgx.geodatenzentrum.de/wmts_basemapde/tile/1.0.0/"
               "de_basemapde_web_raster_grau/default/GLOBAL_WEBMERCATOR/{z}/{y}/{x}.png")


def prozent(wert, stellen=1):
    return f"{wert:.{stellen}%}".replace(".", ",")


def komma(wert, stellen=2):
    return f"{wert:.{stellen}f}".replace(".", ",")


def tausender(zahl):
    return f"{zahl:,.0f}".replace(",", ".")


MONATE = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli",
          "August", "September", "Oktober", "November", "Dezember"]


def kw_beschreibung(kw):
    """Beschreibt eine Kalenderwoche ohne konkretes Jahr, z. B. 'Mitte Juli'."""
    mitte = pd.Timestamp.fromisocalendar(2026, kw, 4)        # Donnerstag als Wochenmitte
    teil = "Anfang" if mitte.day <= 10 else "Mitte" if mitte.day <= 20 else "Ende"
    return f"{teil} {MONATE[mitte.month - 1]}"

@st.cache_data
def ml_daten_laden():
    return pd.read_csv("data/ml_data.csv")


@st.cache_data
def baeume_laden(df):
    """Eine Zeile pro Baum (für die Karte), ergänzt um Straßenname aus den bereinigten Daten."""
    baeume = df.drop_duplicates("id")[["id", "lat", "lng", "gattung_deutsch", "pflanzjahr"] + GATTUNG_SPALTEN]
    bereinigt = pd.read_csv("data/cleaned_data.csv", usecols=["id", "strname"])
    strassen = bereinigt.drop_duplicates("id").set_index("id")["strname"]
    baeume = baeume.assign(strname=baeume["id"].map(strassen).fillna("unbekannt"))
    gegossene_wochen = df.groupby("id")[TARGET].sum()
    baeume["gegossene_wochen"] = baeume["id"].map(gegossene_wochen)
    return baeume.reset_index(drop=True)


@st.cache_resource
def modelle_trainieren(df):
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    modelle = {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Nearest Centroid": NearestCentroid(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
    }

    zeilen = []
    for name, modell in modelle.items():
        modell.fit(X_train, y_train)
        y_pred = modell.predict(X_test)
        auc = (roc_auc_score(y_test, modell.predict_proba(X_test)[:, 1])
               if hasattr(modell, "predict_proba") else None)
        zeilen.append({
            "Modell": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": auc,
        })
    return modelle, pd.DataFrame(zeilen), X_test, y_test


df = ml_daten_laden()
BEZUGSJAHR = int(df["jahr"].max())  
baeume = baeume_laden(df)
modelle, ergebnisse, X_test, y_test = modelle_trainieren(df)
rf = modelle["Random Forest"]
rf_werte = ergebnisse.set_index("Modell").loc["Random Forest"]
baseline_acc = ergebnisse.set_index("Modell").loc["Baseline", "Accuracy"]

ist_baseline = ergebnisse["Modell"].str.startswith("Baseline")
ergebnisse_sortiert = pd.concat([ergebnisse[ist_baseline],
                                 ergebnisse[~ist_baseline].sort_values("Accuracy", ascending=False)])
modell_reihenfolge = ergebnisse_sortiert["Modell"].tolist()

tab1, tab2, tab3, tab4 = st.tabs(["🎯 Vorbereitung", "🤖 Modelltraining",
                                  "🗺️ Vorhersage", "🔢 Raw Data"])


# Tab 1: Ziel & Datenaufbereitung

with tab1:
    st.header("Ziel und Methode")

    st.subheader("Forschungsfrage")
    st.markdown(
        "Wie wahrscheinlich wird ein betreuter Straßenbaum in Charlottenburg-Wilmersdorf "
        "in einer bestimmten Sommerwoche (Mai–August) von Freiwilligen gegossen?"
    )

    st.subheader("Methode: Klassifikation")
    st.markdown(
        """
        - Um die Genauigkeit des Modells überprüfen und die Ergebnisse besser beobachten zu können,
          wird eine **Klassifikation** verwendet: Die Zielvariable `gegossen_woche` hat nur zwei Werte –
          **1** = in dieser Woche mindestens einmal gegossen, **0** = nicht gegossen.
        - Beobachtet wird jedoch die **Gießwahrscheinlichkeit**: Das Modell berechnet für jede Woche eine
          Wahrscheinlichkeit (`predict_proba`). Liegt sie über 50 %, wird die Woche als „gegossen“ (1) eingestuft.
        """
    )

    st.subheader("Features")
    st.markdown(
        """
        - Ø Tageshöchsttemperatur der Woche
        - Niederschlagssumme der Woche
        - Anzahl Hitzetage (> 28 °C) in der Woche
        - Kalenderwoche
        - Gießung in der Vorwoche (0/1)
        - Baumalter
        - Standort (lat/lng)
        - Baumgattung (One-Hot: Top 8 + „Sonstige“)
        """
    )

    st.subheader("Train/Test-Split")
    st.markdown("- 80 % Training\n- 20 % Test")
    st.divider()

    st.header("Datenaufbereitung")
    st.markdown(
        """
        Um eine Gießwahrscheinlichkeit vorhersagen zu können, muss der Datensatz Zeiträume **mit und ohne** Gießen
        enthalten. Die bereinigten Daten erfüllen das in mehreren Punkten nicht:

        - **Nur Gießvorgänge erfasst:** Tage ohne Gießen fehlen – ein Modell könnte so nie lernen, wann **nicht** gegossen wird.
        - **Tagesebene zu fein:** Ergänzt man alle Tage ohne Gießen, sind rund 97 % der Fälle „nicht gegossen“.
          Die Klassen wären so unausgeglichen, dass ein Modell praktisch immer „nicht gegossen“ vorhersagt.
        - **Viele Bäume nur kurzzeitig betreut:** Rund drei Viertel der Bäume wurden nur in einem einzigen Jahr gegossen.
        - **Gießmenge kaum vorhersagbar:** Wie viel gegossen wird, hängt vor allem von Gewohnheiten ab (|r| ≤ 0,10 mit allen
          Features). Modelliert wird daher nicht die Menge, sondern die Wahrscheinlichkeit, dass gegossen wird.
        """
    )

    # ---------- Anpassung ----------
    st.subheader("Anpassung")
    st.markdown(
        """
        1. **Tag → Woche:** Vorhergesagt wird, ob ein Baum in einer Kalenderwoche gegossen wird.
        2. **Wochen ohne Gießen ergänzt:** Für jeden Baum wurde jede Woche angelegt, fehlende Wochen erhalten den Wert 0.
        3. **Zeitraum:** Nur Mai–August (ca. 85 % aller Gießvorgänge), auf vollständige Kalenderwochen (Mo–So) erweitert.
        4. **Nur betreute Bäume:** Bäume, die in mindestens zwei Jahren gegossen wurden.
        5. **Wetter pro Woche:** Ø Tageshöchsttemperatur, Niederschlagssumme und Anzahl Hitzetage (> 28 °C).
        6. **Neues Feature `vorwoche`:** Wurde der Baum in der Woche davor gegossen?
        7. **Zielvariable:** `gegossen_woche` (0/1), Ausgabe als Wahrscheinlichkeit.
        """
    )
    anteil_1 = df[TARGET].mean()
    b1, b2, b3 = st.columns(3)
    b1.metric("Zeilen (Baum × Woche)", tausender(len(df)))
    b2.metric("Betreute Bäume", tausender(df["id"].nunique()))
    b3.metric("Anteil „gegossen“", prozent(anteil_1))


# Tab 2: Modelltraining

with tab2:
    st.header("Modellvergleich")

    st.subheader("Accuracy")
    st.bar_chart(ergebnisse_sortiert, x="Modell", y="Accuracy", sort=False, x_label="Modell", y_label="Accuracy")

    st.subheader("Recall, F1 und ROC-AUC")
    lang = (ergebnisse.drop(columns=["Accuracy", "Precision"])
            .melt(id_vars="Modell", var_name="Kennzahl", value_name="Wert")
            .dropna())
    fig = px.bar(lang, x="Modell", y="Wert", color="Kennzahl", barmode="group",
                 category_orders={"Modell": modell_reihenfolge},
                 color_discrete_sequence=["#4C8BC9", "#E8A33D", "#5BAA6A"])
    fig.update_layout(yaxis_range=[0, 1], xaxis_title="Modell", yaxis_title="Wert",
                      margin={"l": 0, "r": 0, "t": 20, "b": 0}, legend_title_text="")
    st.plotly_chart(fig, width="stretch")

    with st.expander("Alle Kennzahlen als Tabelle"):
        tabelle = ergebnisse_sortiert.set_index("Modell")
        st.dataframe(tabelle.style.format("{:.3f}", na_rep="–"), width="stretch")
    st.divider()

    st.header("Bestes Modell: Random Forest")
    y_pred_rf = rf.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_rf).ravel()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", prozent(rf_werte["Accuracy"]))
    m2.metric("Precision", prozent(rf_werte["Precision"]))
    m3.metric("Recall", prozent(rf_werte["Recall"]))
    m4.metric("ROC-AUC", komma(rf_werte["ROC-AUC"]))

    links, rechts = st.columns([3, 2])
    with links:
        st.subheader("Confusion Matrix")
        cm = pd.DataFrame([[tn, fp], [fn, tp]],
                          index=["nicht gegossen", "gegossen"], columns=["nicht gegossen", "gegossen"])
        fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                           labels={"x": "Vorhergesagt", "y": "Tatsächlich", "color": "Anzahl"})
        fig_cm.update_layout(margin={"l": 0, "r": 0, "t": 20, "b": 0}, coloraxis_showscale=False)
        st.plotly_chart(fig_cm, width="stretch")
    with rechts:
        st.subheader("Lesehilfe")
        st.markdown(
            f"""
            - **True Negatives ({tn}):** richtig als „nicht gegossen“ erkannt
            - **False Positives ({fp}):** fälschlich als „gegossen“ vorhergesagt
            - **False Negatives ({fn}):** tatsächlich gegossen, aber übersehen
            - **True Positives ({tp}):** richtig als „gegossen“ erkannt
            """
        )

    st.divider()

    st.header("Ergebnis und Analyse")
    st.markdown(
        f"""
        - Der **Random Forest** erzielt mit einer Accuracy von {prozent(rf_werte['Accuracy'])} das beste Ergebnis
          und übertrifft die Baseline ({prozent(baseline_acc)}) deutlich. Er kann nichtlineare Zusammenhänge erfassen,
          z. B. den Saisonverlauf über die Kalenderwoche oder das Zusammenspiel von Hitze und fehlendem Regen.
        - **Vergleich der Modelle:** Die Logistic Regression erfasst nur lineare Zusammenhänge und liegt nur knapp über
          der Baseline. Nearest Centroid erkennt zwar die meisten Gießwochen (hoher Recall), erzeugt dabei aber sehr viele
          Fehlalarme und hat deshalb die niedrigste Accuracy. Die baumbasierten Modelle (Decision Tree, Random Forest)
          finden den besten Kompromiss.
        - Wenn der Random Forest eine Gießwoche vorhersagt, liegt er in {prozent(rf_werte['Precision'])} der Fälle richtig
          (Precision); er erkennt jedoch nur etwa ein Viertel aller tatsächlich gegossenen Wochen
          (Recall {prozent(rf_werte['Recall'])}).
        - Der Recall ist niedrig, weil viele Gießvorgänge von Faktoren abhängen, die nicht in den Daten enthalten sind
          (z. B. Zeit oder Urlaub der Freiwilligen).
        - Mit einem **ROC-AUC von {komma(rf_werte['ROC-AUC'])}** ordnet das Modell gegossene und nicht gegossene Wochen
          deutlich besser ein als der Zufall (0,5). Die ausgegebene **Wahrscheinlichkeit** ist daher aussagekräftig.
        - Die wichtigsten Einflussfaktoren sind das **Gießverhalten der Vorwoche**, die **Temperatur** und der
          **Niederschlag**. Baumgattung und Baumalter spielen kaum eine Rolle.
        """
    )


# Tab 3: Interaktive Vorhersage

with tab3:
    st.header("Gießwahrscheinlichkeit für einen Baum vorhersagen")
    # ---------- Auswahl-Zustand ----------
    if "baum_id" not in st.session_state:
        st.session_state["baum_id"] = baeume.sort_values("gegossene_wochen", ascending=False)["id"].iloc[0]
    if "letzter_klick" not in st.session_state:
        st.session_state["letzter_klick"] = None

    gewaehlt = baeume.set_index("id").loc[st.session_state["baum_id"]]
    # Baumalter: bezogen auf das aktuellste Jahr im Datensatz (das Jahr selbst ist kein Feature des Modells)
    baumalter = BEZUGSJAHR - int(gewaehlt["pflanzjahr"])

    karte_spalte, eingabe_spalte = st.columns([3, 2])

    # ---------- Karte ----------
    with karte_spalte:
        karte = folium.Map(location=[gewaehlt["lat"], gewaehlt["lng"]], zoom_start=15, tiles=None)
        folium.TileLayer(tiles=BASEMAP_URL, attr="© GeoBasis-DE / BKG (2026), CC BY 4.0",
                         name="basemap.de Grau", opacity=0.5).add_to(karte)

        for _, baum in baeume.iterrows():
            ist_gewaehlt = baum["id"] == st.session_state["baum_id"]
            folium.CircleMarker(
                location=[baum["lat"], baum["lng"]],
                radius=10 if ist_gewaehlt else 6,
                color="white",
                weight=1.5,
                fill=True,
                fill_color="#D7263D" if ist_gewaehlt else "#2E7D32",
                fill_opacity=1,
                tooltip=f"{baum['gattung_deutsch']} · {baum['strname']} · gepflanzt {baum['pflanzjahr']}",
            ).add_to(karte)

        klick = st_folium(karte, height=520, use_container_width=True,
                          returned_objects=["last_object_clicked"], key="baumkarte")

    # Klick auswerten: nächstgelegenen Baum zur Klickposition finden
    if klick and klick.get("last_object_clicked"):
        punkt = klick["last_object_clicked"]
        position = (round(punkt["lat"], 6), round(punkt["lng"], 6))
        if position != st.session_state["letzter_klick"]:
            st.session_state["letzter_klick"] = position
            abstand = (baeume["lat"] - punkt["lat"]) ** 2 + (baeume["lng"] - punkt["lng"]) ** 2
            neue_id = baeume.loc[abstand.idxmin(), "id"]
            if neue_id != st.session_state["baum_id"]:
                st.session_state["baum_id"] = neue_id
                st.rerun()

    # ---------- Eingaben ----------
    with eingabe_spalte:
        st.subheader("Ausgewählter Baum")
        st.markdown(
            f"**Gattung:** {gewaehlt['gattung_deutsch']}  \n"
            f"**Gepflanzt:** {gewaehlt['pflanzjahr']} ({baumalter} Jahre)  \n"
            f"**Bisher gegossene Wochen:** {int(gewaehlt['gegossene_wochen'])}"
        )

        kw = st.slider("Kalenderwoche", min_value=18, max_value=36, value=29)
        st.caption(f"KW {kw} ≈ {kw_beschreibung(kw)}")
        temp = st.slider("Ø Tageshöchsttemperatur der Woche (°C)", 10.0, 36.0, 28.0, step=0.5)
        regen = st.slider("Niederschlag in der Woche (mm)", 0.0, 60.0, 0.0, step=1.0)
        hitze = st.slider("Hitzetage (> 28 °C) in der Woche", 0, 7, 4)
        vorwoche = st.radio("In der Vorwoche gegossen?", ["nein", "ja"], horizontal=True)

    # ---------- Vorhersage ----------
    def eingabe_zeile(temperatur):
        zeile = {
            "lng": gewaehlt["lng"],
            "lat": gewaehlt["lat"],
            "temp_max_mittel": temperatur,
            "niederschlag_summe": regen,
            "hitzetage": hitze,
            "kalenderwoche": kw,
            "vorwoche": 1 if vorwoche == "ja" else 0,
            "baumalter": baumalter,
        }
        zeile.update({spalte: int(gewaehlt[spalte]) for spalte in GATTUNG_SPALTEN})
        return zeile

    neu = pd.DataFrame([eingabe_zeile(temp)])[FEATURES]
    wahrscheinlichkeit = rf.predict_proba(neu)[0, 1]

    st.divider()
    st.metric("Gießwahrscheinlichkeit in dieser Woche", prozent(wahrscheinlichkeit, 0))


# Tab 4: Raw Data

with tab4:
    st.header("ML-Datensatz")
    st.caption("1 Zeile = 1 Baum in einer Kalenderwoche (Mai–August, nur betreute Bäume)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Zeilen", tausender(df.shape[0]))
    c2.metric("Spalten", df.shape[1])
    c3.metric("Fehlende Werte", int(df.isna().sum().sum()))
    c4.metric("Duplikate", int(df.duplicated().sum()))

    st.subheader("Spalten des Datensatzes")
    bedeutung = {
        "id": "Eindeutige Baum-ID",
        "montag": "Montag der Kalenderwoche",
        "gegossen_woche": "Zielvariable: in dieser Woche gegossen (1) oder nicht (0)",
        "temp_max_mittel": "Ø Tageshöchsttemperatur der Woche (°C)",
        "niederschlag_summe": "Niederschlagssumme der Woche (mm)",
        "hitzetage": "Anzahl Tage über 28 °C in der Woche",
        "kalenderwoche": "Kalenderwoche (ISO)",
        "jahr": "Jahr",
        "vorwoche": "In der Vorwoche gegossen (1) oder nicht (0)",
        "lng": "Geografische Länge",
        "lat": "Geografische Breite",
        "gattung_deutsch": "Baumgattung (deutsch)",
        "pflanzjahr": "Pflanzjahr des Baums",
        "baumalter": "Baumalter im jeweiligen Jahr",
    }
    spalten = pd.DataFrame({
        "Spalte": df.columns,
        "Datentyp": df.dtypes.astype(str).values,
        "Bedeutung": [bedeutung.get(s, "One-Hot-Spalte der Gattung (1 = diese Gattung)")
                      for s in df.columns],
    })
    st.table(spalten.set_index("Spalte"))

    st.subheader("Datentabelle")
    st.dataframe(df, width="stretch")
    st.download_button("CSV herunterladen", df.to_csv(index=False).encode("utf-8"),
                       file_name="ml_data.csv", mime="text/csv")
