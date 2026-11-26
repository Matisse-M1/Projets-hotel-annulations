# Tableau de bord Streamlit : les annulations de deux hôtels (Lisbonne et Algarve)
# Les choix de nettoyage, les définitions des indicateurs et les variables du modèle
# sont ceux du notebook : modifiez-les ici si vous les modifiez dans le notebook.

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score

st.set_page_config(page_title="Annulations hôtels", layout="wide")


def fr(nombre, decimales=0):
    # écrit un nombre à la française : 25 950 266 ou 0,76
    return f"{nombre:,.{decimales}f}".replace(",", " ").replace(".", ",")


def pc(proportion):
    # écrit une proportion en pourcentage : 37,3 %
    return f"{100 * proportion:.1f}".replace(".", ",") + " %"


# ---------- 1. Les données (mêmes choix que l'étape 1 du notebook) ----------
@st.cache_data
def charger():
    donnees = pd.read_csv("reservations_hotels.csv")
    donnees["enfants"] = donnees["enfants"].fillna(0)
    a_retirer = (
        (donnees["prix_nuit"] < 0)
        | (donnees["prix_nuit"] > 1000)
        | (donnees["nuits"] == 0)
        | ((donnees["adultes"] + donnees["enfants"]) == 0)
    )
    propres = donnees[~a_retirer].copy()
    propres["ca"] = propres["nuits"] * propres["prix_nuit"]   # CA = nuits × prix d'une nuit
    return propres


propres = charger()


# ---------- 2. Les indicateurs (mêmes définitions que l'étape 2) ----------
def indicateurs(t):
    realisees = t[t["annulee"] == 0]
    annulees = t[t["annulee"] == 1]
    return {
        "taux": t["annulee"].mean(),
        "ca": realisees["ca"].sum(),
        "nuits": realisees["nuits"].sum(),
        "prix": realisees["ca"].sum() / realisees["nuits"].sum(),
        "ca_annule": annulees["ca"].sum(),
    }


# ---------- 3. Le modèle (mêmes choix que l'étape 3) ----------
NUMERIQUES = ["delai_reservation", "nuits", "adultes", "enfants",
              "client_habitue", "annulations_precedentes", "prix_nuit"]
QUALITATIVES = ["hotel", "segment", "type_client", "depot"]


@st.cache_resource
def entrainer():
    X = pd.get_dummies(propres[NUMERIQUES + QUALITATIVES], columns=QUALITATIVES, dtype=int)
    y = propres["annulee"]
    avant_2017 = propres["date_arrivee"] < "2017-01-01"
    modele = LogisticRegression(max_iter=3000)
    modele.fit(X[avant_2017], y[avant_2017])
    proba_test = modele.predict_proba(X[~avant_2017])[:, 1]
    return modele, list(X.columns), y[~avant_2017], proba_test


modele, colonnes, y_test, proba_test = entrainer()

# ---------- Mise en page ----------
st.title("Les annulations de deux hôtels portugais")
st.caption("Réservations dont l'arrivée est prévue entre le 1er juillet 2015 et le 31 août 2017.")

choix_hotel = st.sidebar.selectbox("Hôtel", ["Les deux hôtels", "Lisbonne", "Algarve"])
vue = propres if choix_hotel == "Les deux hôtels" else propres[propres["hotel"] == choix_hotel]

onglet1, onglet2, onglet3 = st.tabs(["Indicateurs", "Qui annule ?", "Prévoir une réservation"])

# ----- Onglet 1 : indicateurs -----
with onglet1:
    ind = indicateurs(vue)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Taux d'annulation", pc(ind["taux"]))
    c2.metric("CA réalisé", fr(ind["ca"]) + " €")
    c3.metric("Nuits vendues", fr(ind["nuits"]))
    c4.metric("Prix moyen par nuit", fr(ind["prix"], 2) + " €")
    c5.metric("CA annulé", fr(ind["ca_annule"]) + " €")

    st.subheader("CA réalisé par mois d'arrivée (€)")
    realise = vue[vue["annulee"] == 0].copy()
    realise["periode"] = pd.to_datetime(realise["date_arrivee"]).dt.to_period("M").dt.to_timestamp()
    colonne_groupe = "hotel" if choix_hotel == "Les deux hôtels" else None
    if colonne_groupe:
        courbe = realise.pivot_table(index="periode", columns="hotel", values="ca", aggfunc="sum")
    else:
        courbe = realise.groupby("periode")["ca"].sum().to_frame(choix_hotel)
    st.line_chart(courbe)

# ----- Onglet 2 : qui annule ? -----
with onglet2:
    vue2 = vue.copy()
    vue2["classe_delai"] = pd.cut(
        vue2["delai_reservation"], [-1, 7, 30, 90, 180, 365, 1000],
        labels=["0-7 j", "8-30 j", "31-90 j", "91-180 j", "181-365 j", "> 365 j"])
    gauche, droite = st.columns(2)
    with gauche:
        st.subheader("Taux d'annulation selon le délai de réservation")
        st.bar_chart(vue2.groupby("classe_delai", observed=True)["annulee"].mean())
        st.subheader("Taux d'annulation selon le dépôt")
        st.bar_chart(vue2.groupby("depot")["annulee"].mean())
    with droite:
        st.subheader("Taux d'annulation selon le segment")
        st.bar_chart(vue2.groupby("segment")["annulee"].mean())
        st.subheader("Taux d'annulation selon le type de client")
        st.bar_chart(vue2.groupby("type_client")["annulee"].mean())

# ----- Onglet 3 : prévoir une réservation -----
with onglet3:
    st.write("Le modèle (régression logistique) est appris sur les arrivées d'avant 2017 "
             "et évalué sur celles de 2017, avec les seules informations connues à la réservation.")
    seuil = st.slider("Seuil d'alerte : on signale la réservation si sa probabilité d'annulation l'atteint",
                      0.1, 0.9, 0.5, 0.05)
    prevision_test = (proba_test >= seuil).astype(int)
    m1, m2, m3 = st.columns(3)
    m1.metric("Exactitude (test 2017)", pc(accuracy_score(y_test, prevision_test)))
    m2.metric("Précision", pc(precision_score(y_test, prevision_test, zero_division=0)))
    m3.metric("Rappel", pc(recall_score(y_test, prevision_test)))
    st.caption("Référence : annoncer « non annulée » pour tout le monde donne une exactitude de "
               + pc(1 - y_test.mean()) + " sur 2017.")

    st.subheader("Une nouvelle réservation")
    a, b, c = st.columns(3)
    hotel = a.selectbox("Hôtel de la réservation", sorted(propres["hotel"].unique()))
    segment = a.selectbox("Segment", sorted(propres["segment"].unique()))
    type_client = a.selectbox("Type de client", sorted(propres["type_client"].unique()))
    depot = b.selectbox("Dépôt", sorted(propres["depot"].unique()))
    delai = b.number_input("Délai de réservation (jours)", 0, 800, 60)
    nuits = b.number_input("Nuits", 1, 70, 3)
    adultes = c.number_input("Adultes", 1, 10, 2)
    enfants = c.number_input("Enfants", 0, 10, 0)
    prix = c.number_input("Prix par nuit (€)", 0.0, 600.0, 100.0)
    habitue = a.selectbox("Client déjà venu ?", ["Non", "Oui"])
    precedentes = b.number_input("Annulations précédentes du client", 0, 30, 0)

    ligne = pd.DataFrame([{
        "delai_reservation": delai, "nuits": nuits, "adultes": adultes, "enfants": enfants,
        "client_habitue": 1 if habitue == "Oui" else 0,
        "annulations_precedentes": precedentes, "prix_nuit": prix,
        "hotel": hotel, "segment": segment, "type_client": type_client, "depot": depot}])
    ligne = pd.get_dummies(ligne, columns=QUALITATIVES, dtype=int)
    ligne = ligne.reindex(columns=colonnes, fill_value=0)      # mêmes colonnes que l'entraînement
    probabilite = modele.predict_proba(ligne)[0, 1]

    st.metric("Probabilité d'annulation", pc(probabilite))
    if probabilite >= seuil:
        st.warning("Réservation à risque : probabilité au-dessus du seuil d'alerte.")
    else:
        st.success("Réservation sans alerte : probabilité sous le seuil.")
