import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Giess den Kiez", page_icon="🌱", layout="wide")

st.title("Giess den Kiez")
st.markdown(
    """
    Aus meinem Interesse an Urban Design und Grünraumplanung ist dieses Projekt entstanden.
    Es basiert auf dem öffentlichen Projekt **[Gieß den Kiez](https://www.giessdenkiez.de)**
    vom CityLAB Berlin. „Gieß den Kiez“ ist eine Webanwendung, die seit 2020 dokumentiert,
    welche Straßenbäume in Berlin gegossen werden. Auf einer interaktiven Karte lassen sich
    Art, Alter und Wasserbedarf der einzelnen Bäume einsehen. Wer einen Baum gießt, kann dies
    in der App eintragen – die Angabe wird anschließend in einer öffentlichen Datenbank gespeichert.
    
    Die Gießdaten werden regelmäßig im [GitHub-Repository der Technologiestiftung Berlin](https://github.com/technologiestiftung/giessdenkiez-de-opendata/tree/main)
    veröffentlicht und bilden die Grundlage dieser Analyse. Da das Wetter eine wichtige Rolle
    für das Gießverhalten spielt, wurden sie um tägliche Wetterdaten von [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) ergänzt.
    
    Mich interessieren dabei vor allem zwei Fragen:
    1. Welche Faktoren – Baumgattung, Baumalter, Jahreszeit und Wetter – beeinflussen, ob ein Baum gegossen wird?
    2. Lässt sich mit Machine Learning vorhersagen, wie wahrscheinlich ein betreuter Baum in einer bestimmten Sommerwoche gegossen wird?
    """
    )

st.subheader("Gieß den Kiez Website")

components.iframe("https://www.giessdenkiez.de", height=650, scrolling=True)
st.caption("Quelle: giessdenkiez.de (CityLAB Berlin)")

