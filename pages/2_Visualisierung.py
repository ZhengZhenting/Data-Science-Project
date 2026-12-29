import pandas as pd
import plotly.express as px
import streamlit as st

st.title("Visualisierung")
st.markdown(
    "Die folgenden Visualisierungen zeigen, **wo**, **bei welchem Wetter** und **mit wie viel Wasser** "
    "in Charlottenburg-Wilmersdorf gegossen wird."
)

TEMP_KLASSEN = ["<20", "20–23", "23–26", "26–29", "29–32", ">32"]
MENGE_KLASSEN = ["1–10 l", "11–25 l", "26–50 l", ">50 l"]
BASEMAP_URL = ("https://sgx.geodatenzentrum.de/wmts_basemapde/tile/1.0.0/"
               "de_basemapde_web_raster_grau/default/GLOBAL_WEBMERCATOR/{z}/{y}/{x}.png")


def temp_klasse(t):
    if t < 20:
        return "<20"
    elif t < 23:
        return "20–23"
    elif t < 26:
        return "23–26"
    elif t < 29:
        return "26–29"
    elif t < 32:
        return "29–32"
    else:
        return ">32"


def menge_klasse(liter):
    if liter <= 10:
        return "1–10 l"
    elif liter <= 25:
        return "11–25 l"
    elif liter <= 50:
        return "26–50 l"
    else:
        return ">50 l"


def komma(zahl, stellen=1):
    return f"{zahl:.{stellen}f}".replace(".", ",")


@st.cache_data
def daten_laden():
    df = pd.read_csv("data/cleaned_data.csv")
    df["datum"] = pd.to_datetime(df["datum"])
    df["temp_klasse"] = df["temp_max(°C)"].apply(temp_klasse)
    df["menge_klasse"] = df["bewaesserungsmenge_in_liter"].apply(menge_klasse)
    df["regentag"] = df["niederschlag(mm)"] >= 2
    return df

df = daten_laden()

# Visualisierung 1: Geografische Verteilung
st.header("1. Geografische Verteilung des Gießverhaltens")

baeume = df.groupby("id").agg(
    lat=("lat", "first"),
    lng=("lng", "first"),
    strname=("strname", "first"),
    gattung=("gattung_deutsch", "first"),
    giessvorgaenge=("id", "size"),
    liter=("bewaesserungsmenge_in_liter", "sum"),
).reset_index()
top8 = baeume["gattung"].value_counts().head(8).index
baeume["gattung"] = baeume["gattung"].where(baeume["gattung"].isin(top8), "Sonstige")

fig1 = px.scatter_map(
    baeume, lat="lat", lon="lng", color="gattung",
    size="giessvorgaenge", size_max=18,
    hover_name="strname",
    hover_data={"gattung": True, "giessvorgaenge": True, "liter": True, "lat": False, "lng": False},
    labels={"gattung": "Gattung", "giessvorgaenge": "Gießvorgänge", "liter": "Liter gesamt"},
    zoom=12, height=600,
    center={"lat": baeume["lat"].mean(), "lon": baeume["lng"].mean()},
    opacity=1,
    color_discrete_sequence=px.colors.qualitative.Bold,
)
fig1.update_layout(
    map_style="white-bg",
    map_layers=[{
        "below": "traces",
        "sourcetype": "raster",
        "source": [BASEMAP_URL],
        "sourceattribution": "© GeoBasis-DE / BKG (2026), CC BY 4.0",
        "opacity": 0.5,
    }],
    margin={"l": 0, "r": 0, "t": 0, "b": 0},
    legend_title_text="Gattung",
)
st.plotly_chart(fig1, width="stretch")

st.markdown(
    """
    **Interpretation**
    - Die gegossenen Bäume liegen überwiegend an Straßen in Wohngebieten.
    - An Hauptverkehrsstraßen, in Geschäftsvierteln und Grünanlagen wird deutlich weniger gegossen.
    - Ein möglicher Grund: Anwohnende kümmern sich stärker um die Bäume direkt vor ihrer Haustür,
      und kurze Wege mit Wasser aus der eigenen Wohnung erleichtern das Gießen.
    """
)
st.divider()

# Visualisierung 2: Gießvorgänge pro Tag nach Temperatur
st.header("2. Gießverhalten pro Tag nach Temperaturgruppen")

pro_tag = (df.groupby("temp_klasse")["datum"].count()
           / df.groupby("temp_klasse")["datum"].nunique())
pro_tag = pro_tag.reindex(TEMP_KLASSEN).round(1)

st.bar_chart(
    pro_tag.rename_axis("Temperatur").reset_index(name="Gießvorgänge pro Tag"),
    x="Temperatur", y="Gießvorgänge pro Tag", sort=False,
    x_label="Tageshöchsttemperatur (°C)", y_label="Gießvorgänge pro Tag",
)

st.markdown(
    f"""
    **Interpretation**
    - Mit steigender Temperatur nimmt die Zahl der Gießvorgänge pro Tag deutlich zu:
      von {komma(pro_tag.iloc[0])} (unter 20 °C) auf {komma(pro_tag.iloc[-1])} (über 32 °C).
    - An heißen Tagen nehmen die Menschen den Wasserbedarf der Stadtbäume offenbar stärker wahr.
    - Die Temperatur ist daher ein wichtiger Faktor für die Gießaktivität und ein gutes Merkmal für das ML-Modell.
    """
)
st.divider()

# Visualisierung 3: Gießverhalten nach Niederschlag
st.header("3. Gießverhalten nach Niederschlag")

regen = df["regentag"].map({True: "Regen (≥ 2 mm)", False: "Kein Regen"})
anteile = regen.value_counts().rename_axis("Situation").reset_index(name="Gießvorgänge")

links, rechts = st.columns([2, 1])
with links:
    fig3 = px.pie(anteile, names="Situation", values="Gießvorgänge",
                  color="Situation",
                  color_discrete_map={"Kein Regen": "#E8A33D", "Regen (≥ 2 mm)": "#4C8BC9"})
    fig3.update_traces(textinfo="percent+label")
    fig3.update_layout(showlegend=False, margin={"l": 0, "r": 0, "t": 20, "b": 0})
    st.plotly_chart(fig3, width="stretch")
with rechts:
    pro_tag_regen = df.groupby("regentag")["datum"].count() / df.groupby("regentag")["datum"].nunique()
    st.metric("Ø Gießvorgänge pro Tag ohne Regen", komma(pro_tag_regen[False]))
    st.metric("Ø Gießvorgänge pro Tag mit Regen", komma(pro_tag_regen[True]))

st.markdown(
    """
    **Interpretation**
    - An Regentagen (≥ 2 mm Niederschlag) wird deutlich seltener gegossen als an regenfreien Tagen.
    - Viele Menschen sehen bei Regen offenbar keinen zusätzlichen Wasserbedarf der Bäume.
    - Trotzdem wird auch an Regentagen gegossen – vermutlich aus Gewohnheit oder weil leichter Regen
      den Boden kaum durchfeuchtet.
    """
)
st.divider()

# Visualisierung 4: Gießmenge je Temperaturklasse
st.header("4. Verteilung der Gießmenge je Temperaturklasse (%)")

tabelle = pd.crosstab(df["temp_klasse"], df["menge_klasse"], normalize="index") * 100
tabelle = tabelle.reindex(index=TEMP_KLASSEN, columns=MENGE_KLASSEN)

fig4 = px.imshow(
    tabelle.round(0), text_auto=".0f", color_continuous_scale="Blues",
    zmin=0, zmax=50, aspect="auto",
    labels={"x": "Gießmenge pro Vorgang", "y": "Tageshöchsttemperatur (°C)", "color": "Anteil (%)"},
)
fig4.update_layout(margin={"l": 0, "r": 0, "t": 20, "b": 0})
st.plotly_chart(fig4, width="stretch")

st.markdown(
    """
    **Interpretation**
    - Die Verteilung der Gießmengen ist in allen Temperaturklassen nahezu gleich.
    - Bei höheren Temperaturen wird also **häufiger**, aber nicht **mit mehr Wasser pro Vorgang** gegossen.
    - Die Gießmenge hängt eher von den Gewohnheiten der Gießenden ab (z. B. Gießkanne oder Eimer) als vom Wetter.
    """
)