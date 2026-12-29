import json
import urllib.request
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

st.title("Daten-Exploration")

# ============================================================
# Daten laden (mit Cache, damit die Dateien nur einmal gelesen werden)
# ============================================================
GEOJSON_PFAD = Path("data/bezirksgrenzen.geojson")
GEOJSON_URL = "https://tsb-opendata.s3.eu-central-1.amazonaws.com/bezirksgrenzen/bezirksgrenzen.geojson"


@st.cache_data
def bereinigte_daten():
    df = pd.read_csv("data/cleaned_data.csv")
    df["datum"] = pd.to_datetime(df["datum"])
    return df


@st.cache_data
def bezirke_zaehlen():
    # Rohdaten (ganz Berlin) sind mit Semikolon getrennt
    roh = pd.read_csv("data/raw_data.csv", sep=";", usecols=["bezirk"])
    anzahl = roh["bezirk"].value_counts().rename_axis("bezirk").reset_index(name="anzahl")
    anzahl["anteil"] = anzahl["anzahl"] / anzahl["anzahl"].sum()
    return anzahl


@st.cache_data
def bezirksgrenzen_laden():
    # Beim ersten Start herunterladen und lokal speichern, danach nur noch lokal lesen
    if not GEOJSON_PFAD.exists():
        with urllib.request.urlopen(GEOJSON_URL) as antwort:
            GEOJSON_PFAD.write_bytes(antwort.read())
    return json.loads(GEOJSON_PFAD.read_text(encoding="utf-8"))


def namensfeld_finden(geojson, bezirksnamen):
    """Findet die Eigenschaft im GeoJSON, in der die Bezirksnamen stehen."""
    props = geojson["features"][0]["properties"]
    treffer = {
        key: sum(f["properties"].get(key) in bezirksnamen for f in geojson["features"])
        for key in props
    }
    return max(treffer, key=treffer.get)


def tausender(zahl):
    return f"{zahl:,.0f}".replace(",", ".")


df = bereinigte_daten()
bezirke = bezirke_zaehlen()

tab1, tab2, tab3 = st.tabs(["📊 Überblick", "📈 Statistik", "🔢 Raw Data"])

with tab1:
    # ---------- Interaktive Karte ----------
    st.subheader("Gießvorgänge pro Bezirk")

    geojson = bezirksgrenzen_laden()
    namensfeld = namensfeld_finden(geojson, set(bezirke["bezirk"]))
    werte = bezirke.set_index("bezirk")

    # Anzahl und Anteil in die GeoJSON-Eigenschaften schreiben (für den Tooltip)
    for feature in geojson["features"]:
        name = feature["properties"][namensfeld]
        if name in werte.index:
            feature["properties"]["anzahl_text"] = tausender(werte.loc[name, "anzahl"])
            feature["properties"]["anteil_text"] = f"{werte.loc[name, 'anteil']:.1%}".replace(".", ",")
        else:
            feature["properties"]["anzahl_text"] = "keine Daten"
            feature["properties"]["anteil_text"] = "–"

    # Farbklassen (5 Stufen, auf "schöne" Zahlen gerundet)
    maximum = bezirke["anzahl"].max()
    stelle = -int(np.floor(np.log10(maximum))) + 1
    grenzen = list(np.round(np.linspace(0, maximum, 6), stelle))
    grenzen[-1] = max(grenzen[-1], maximum)

    karte = folium.Map(location=[52.52, 13.405], zoom_start=10, tiles=None)
    folium.TileLayer(
        tiles="https://sgx.geodatenzentrum.de/wmts_basemapde/tile/1.0.0/"
              "de_basemapde_web_raster_grau/default/GLOBAL_WEBMERCATOR/{z}/{y}/{x}.png",
        attr="© GeoBasis-DE / BKG (2026), CC BY 4.0",
        name="basemap.de Grau",
    ).add_to(karte)

    # Flächen einfärben + Legende
    folium.Choropleth(
        geo_data=geojson,
        data=bezirke,
        columns=["bezirk", "anzahl"],
        key_on=f"feature.properties.{namensfeld}",
        bins=grenzen,
        fill_color="Greens",
        fill_opacity=0.6,
        line_color="white",
        line_weight=1.5,
        legend_name="Anzahl Gießvorgänge",
    ).add_to(karte)

    # Unsichtbare Ebene für den Tooltip + dicker Rand um Charlottenburg-Wilmersdorf
    folium.GeoJson(
        geojson,
        style_function=lambda f: {
            "fillOpacity": 0,
            "color": "black",
            "weight": 3 if f["properties"][namensfeld] == "Charlottenburg-Wilmersdorf" else 0,
            "opacity": 0.5,
        },
        highlight_function=lambda f: {"weight": 3, "color": "#333333"},
        tooltip=folium.GeoJsonTooltip(
            fields=[namensfeld, "anzahl_text", "anteil_text"],
            aliases=["Bezirk:", "Gießvorgänge:", "Anteil an Berlin:"],
            sticky=True,
        ),
    ).add_to(karte)

    st_folium(karte, height=550, use_container_width=True, returned_objects=[])

    platz1 = bezirke.iloc[0]
    anteil1 = f"{platz1['anteil']:.1%}".replace(".", ",")
    st.caption(
        f"**{platz1['bezirk']}** hat mit {tausender(platz1['anzahl'])} Einträgen "
        f"({anteil1} aller Gießvorgänge in Berlin) die meisten Daten "
        "und wurde daher für die Analyse ausgewählt."
    )

    # ---------- Daten-Übersicht ----------
    st.subheader("Übersicht")
    c1, c2, c3 = st.columns(3)
    c1.metric("Zeilen", tausender(len(df)))
    c2.metric("Spalten", tausender(len(df.columns)))
    c3.metric("Bäume", tausender(df["id"].nunique()))


    # ---------- Spaltenbeschreibung ----------
    st.subheader("Spalten des Datensatzes")
    spalten = pd.DataFrame({
        "Spalte": ["id", "lng, lat", "bezirk", "art_dtsch", "gattung_deutsch", "strname",
                   "pflanzjahr", "timestamp", "bewaesserungsmenge_in_liter", "datum",
                   "temp_max(°C)", "niederschlag(mm)"],
        "Typ": ["Text", "Zahl", "Text", "Text", "Text", "Text",
                "Zahl", "Datum/Zeit", "Zahl", "Datum", "Zahl", "Zahl"],
        "Bedeutung": ["Eindeutige Baum-ID", "Geografische Länge / Breite", "Bezirk",
                      "Baumart (deutsch)", "Baumgattung (deutsch)", "Straßenname",
                      "Pflanzjahr des Baums", "Zeitpunkt des Gießvorgangs",
                      "Gegossene Wassermenge in Litern", "Datum des Gießvorgangs",
                      "Tageshöchsttemperatur (Open-Meteo)", "Tagesniederschlag (Open-Meteo)"],
    })
    st.table(spalten.set_index("Spalte"))

with tab2:
    menge = df["bewaesserungsmenge_in_liter"]
    pro_baum = df.groupby("id").size()          # Anzahl Gießvorgänge je Baum
    baeume = df.drop_duplicates("id")           # eine Zeile pro Baum

    # ---------- 1. Kennzahlen ----------
    st.header("Kennzahlen")
    a, b, c = st.columns(3)
    a.metric("Gießvorgänge", tausender(len(df)))
    b.metric("Gegossene Bäume", tausender(df["id"].nunique()))
    c.metric("Zeitraum", f"{df['datum'].dt.year.min()}–{df['datum'].dt.year.max()}")
    d, e, f = st.columns(3)
    d.metric("Liter gesamt", tausender(menge.sum()))
    e.metric("Median Liter pro Gießvorgang", f"{menge.median():.0f}")
    f.metric("Median Gießvorgänge pro Baum", f"{pro_baum.median():.0f}")

    # ---------- 2. Gießmenge ----------
    st.header("Gießmenge")
    haeufig = (menge.value_counts().head(10)
               .rename_axis("Liter").reset_index(name="Anzahl"))
    haeufig["Liter"] = haeufig["Liter"].astype(int).astype(str)
    st.bar_chart(haeufig, x="Liter", y="Anzahl", sort="-Anzahl",
                 x_label="Gießmenge (Liter)", y_label="Anzahl Gießvorgänge (mal)")

    # ---------- 3. Bäume ----------
    st.header("Bäume")

    st.subheader("Häufigste Gattungen")
    gattungen = (baeume["gattung_deutsch"].value_counts().head(10)
                 .rename_axis("Gattung").reset_index(name="Bäume"))
    st.bar_chart(gattungen, x="Gattung", y="Bäume", sort="-Bäume",
                 x_label="Gattung", y_label="Anzahl Bäume (Stück)")

    st.subheader("Baumalter")
    alter = df["datum"].dt.year.max() - baeume["pflanzjahr"]
    alter_klassen = (alter // 10 * 10).astype(int)        # 0, 10, 20, ... Jahre
    verteilung = alter_klassen.value_counts().sort_index()
    verteilung.index = [f"{k}–{k + 9}" for k in verteilung.index]
    st.bar_chart(verteilung.rename_axis("Alter").reset_index(name="Bäume"),
                 x="Alter", y="Bäume", sort=False,
                 x_label="Baumalter (Jahre)", y_label="Anzahl Bäume (Stück)")

    # ---------- 4. Zeitliche Verteilung ----------
    st.header("Zeitliche Verteilung")
    pro_jahr = (df.groupby(df["datum"].dt.year.astype(str))
                .agg(Gießvorgänge=("id", "size"))
                .rename_axis("Jahr").reset_index())
    st.bar_chart(pro_jahr, x="Jahr", y="Gießvorgänge", sort=False,
                 x_label="Jahr", y_label="Anzahl Gießvorgänge (mal)")

    # ---------- 5. Wetter an Gießtagen ----------
    st.header("Wetter an Gießtagen")
    regen_anteil = f"{(df['niederschlag(mm)'] > 1).mean():.1%}".replace(".", ",")
    temp_klassen = (df["temp_max(°C)"] // 2 * 2).astype(int)   # 2-Grad-Schritte
    temp_vert = temp_klassen.value_counts().sort_index()
    temp_vert.index = [f"{k}–{k + 2}" for k in temp_vert.index]
    st.bar_chart(temp_vert.rename_axis("Temperatur").reset_index(name="Anzahl"),
                 x="Temperatur", y="Anzahl", sort=False,
                 x_label="Tageshöchsttemperatur (°C)", y_label="Anzahl Gießvorgänge (mal)")

with tab3:
    st.header("Bereinigter Datensatz")
    st.write(f"{tausender(len(df))} Zeilen × {len(df.columns)} Spalten")
    st.dataframe(df, width="stretch")