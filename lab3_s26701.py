#!/usr/bin/env python3
"""
LAB3: Deskryptory
Wersja ćwiczeniowa

Cele:
1. Wyznaczyć deskryptory dla obrazu wzorcowego.
2. Znaleźć obiekt na innym obrazie przez porównanie z wzorcem.
3. Śledzić obiekt w kolejnych klatkach filmu.

Ważna uwaga:
- W filmie obiekt może nie występować w każdej klatce.
- Jeżeli obiekt nie został wiarygodnie wykryty, nie należy go zaznaczać.

Instrukcja pracy:
- Uzupełniaj kolejne bloki TODO po kolei.
- Najpierw uruchom część dla pojedynczego obrazu.
- Dopiero po poprawnym działaniu przejdź do części wideo.
- Możesz użyć metody ORB, BRISK lub SIFT.
"""

import argparse
import os
import sys
import time
from typing import Optional, Tuple

# Linux issue
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np


# ============================================================
# TODO 1: Utworzenie detektora i matchera
# ============================================================

def utworz_detektor(nazwa_metody: str = "ORB"):
    """
    Tworzy detektor / ekstraktor cech.

    TODO:
    - Dodaj obsługę wybranej metody, np. ORB
    - Opcjonalnie dodaj BRISK lub SIFT
    - Zwróć obiekt detektora OpenCV
    """
    metoda = nazwa_metody.upper()
    if metoda == "ORB":
        return cv2.ORB_create(nfeatures=2000)
    elif metoda == "BRISK":
        return cv2.BRISK_create()
    elif metoda == "SIFT":
        return cv2.SIFT_create()
    else:
        raise ValueError(f"Nieznana metoda: {nazwa_metody}. Dostępne: ORB, BRISK, SIFT")


def utworz_matcher(nazwa_metody: str = "ORB"):
    """
    Tworzy matcher zgodny z typem deskryptora.

    TODO:
    - Dla ORB/BRISK użyj BFMatcher z NORM_HAMMING
    - Dla SIFT użyj BFMatcher z NORM_L2
    - Zwróć obiekt matchera
    """
    metoda = nazwa_metody.upper()
    if metoda in ("ORB", "BRISK"):
        return cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    else:
        index_params = {"algorithm": 1, "trees": 5}  # FLANN_INDEX_KDTREE = 1
        search_params = {"checks": 50}
        return cv2.FlannBasedMatcher(index_params, search_params)


# ============================================================
# TODO 2: Wyznaczanie punktów kluczowych i deskryptorów
# ============================================================

def wyznacz_cechy(
    obraz_szary: np.ndarray,
    detektor
) -> Tuple[list, Optional[np.ndarray]]:
    """
    Wykrywa punkty kluczowe i oblicza deskryptory.

    TODO:
    - Użyj funkcji detectAndCompute(...)
    - Zwróć punkty kluczowe oraz deskryptory
    """
    punkty, deskryptory = detektor.detectAndCompute(obraz_szary, None)
    return punkty, deskryptory


# ============================================================
# TODO 3: Dopasowanie deskryptorów
# ============================================================

def dopasuj_deskryptory(
    deskryptory_wzorca: np.ndarray,
    deskryptory_obrazu: np.ndarray,
    matcher
):
    """
    Dopasowuje deskryptory pomiędzy wzorcem i obrazem analizowanym.

    TODO:
    - Sprawdź, czy deskryptory nie są puste
    - Użyj knnMatch(...)
    - Zastosuj test Lowe'a
    - Zwróć listę dobrych dopasowań
    """
    if deskryptory_wzorca is None or deskryptory_obrazu is None:
        return []
    if len(deskryptory_wzorca) < 2 or len(deskryptory_obrazu) < 2:
        return []

    dopasowania = matcher.knnMatch(deskryptory_wzorca, deskryptory_obrazu, k=2)

    dobre = []
    for para in dopasowania:
        if len(para) == 2:
            m, n = para
            if m.distance < 0.80 * n.distance:
                dobre.append(m)
    return dobre


# ============================================================
# TODO 4: Lokalizacja obiektu
# ============================================================

def zlokalizuj_obiekt(
    punkty_wzorca,
    punkty_obrazu,
    dopasowania,
    ksztalt_wzorca
):
    """
    Lokalizuje obiekt na podstawie dopasowanych punktów.

    UWAGA:
    - Obiekt należy uznać za wykryty tylko wtedy, gdy liczba i jakość dopasowań
      są wystarczające.
    - Jeżeli obiekt nie został wiarygodnie wykryty, funkcja powinna zwrócić None.

    TODO:
    - Sprawdź, czy liczba dopasowań jest wystarczająca
    - Pobierz współrzędne punktów odpowiadających sobie
    - Oblicz homografię za pomocą cv2.findHomography(...)
    - Odrzuć przypadki, w których homografia nie została wyznaczona poprawnie
    - Przekształć narożniki obrazu wzorcowego
    - Zwróć przekształcone narożniki i maskę inlierów
    - Jeśli obiekt nie został wiarygodnie znaleziony, zwróć None
    """
    MIN_DOPASOWANIA = 20
    MIN_INLIEROW = 12
    MIN_RATIO_INLIEROW = 0.30  # co najmniej 30% dopasowań musi być inlierami

    if len(dopasowania) < MIN_DOPASOWANIA:
        return None, None

    pts_wzorca = np.float32(
        [punkty_wzorca[m.queryIdx].pt for m in dopasowania]
    ).reshape(-1, 1, 2)
    pts_obrazu = np.float32(
        [punkty_obrazu[m.trainIdx].pt for m in dopasowania]
    ).reshape(-1, 1, 2)

    H, maska = cv2.findHomography(pts_wzorca, pts_obrazu, cv2.RANSAC, 5.0)

    if H is None:
        return None, None

    liczba_inlierow = int(np.sum(maska))
    ratio_inlierow = liczba_inlierow / len(dopasowania)

    if liczba_inlierow < MIN_INLIEROW:
        return None, None

    if ratio_inlierow < MIN_RATIO_INLIEROW:
        return None, None

    h, w = ksztalt_wzorca
    narozniki_wzorca = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    narozniki = cv2.perspectiveTransform(narozniki_wzorca, H)

    # odrzuć zdegenerowane/zbyt małe obszary
    area = cv2.contourArea(narozniki)
    if area < 500:
        return None, None

    # odrzuć jeśli czworokąt nie jest wypukły
    hull = cv2.convexHull(narozniki)
    hull_area = cv2.contourArea(hull)
    if hull_area < 1 or area / hull_area < 0.7:
        return None, None

    # odrzuć zbyt wydłużone lub duże wykrycia
    _, _, bw, bh = cv2.boundingRect(narozniki.astype(np.int32))
    aspect = max(bw, bh) / (min(bw, bh) + 1e-5)
    if aspect > 8:
        return None, None

    # Convex hull of inlier points, expanded
    inlier_pts = pts_obrazu[maska.ravel() == 1].reshape(-1, 2)
    centroid = inlier_pts.mean(axis=0)
    expanded = centroid + 5.0 * (inlier_pts - centroid)
    hull = cv2.convexHull(expanded.astype(np.float32))

    return hull, maska

CZERWONY = (0, 0, 255)
BIALY    = (255, 255, 255)
CZARNY   = (0, 0, 0)
ZIELONY  = (0, 220, 0)


def tekst(img, napis, pos, skala=0.65, kolor=CZERWONY, grubosc=2):
    """Rysuje napis z czarnym konturem — czytelny na każdym tle."""
    cv2.putText(img, napis, pos, cv2.FONT_HERSHEY_SIMPLEX,
                skala, CZARNY, grubosc + 2, cv2.LINE_AA)
    cv2.putText(img, napis, pos, cv2.FONT_HERSHEY_SIMPLEX,
                skala, kolor,  grubosc,     cv2.LINE_AA)


def pasek_info(img, linie, kolor=CZERWONY):
    """Rysuje kilka linii tekstu w lewym górnym rogu na ciemnym tle."""
    margin, line_h = 6, 22
    h_paska = margin * 2 + line_h * len(linie)
    cv2.rectangle(img, (0, 0), (img.shape[1], h_paska), (30, 30, 30), -1)
    for i, linia in enumerate(linie):
        tekst(img, linia, (margin, margin + line_h * (i + 1) - 4), 0.58, kolor)


# ============================================================
# TODO 5: Wizualizacja wyniku
# ============================================================

def narysuj_obiekt(obraz_bgr: np.ndarray, narozniki) -> np.ndarray:
    """
    Rysuje obszar wykrytego obiektu.

    UWAGA:
    - Jeżeli narozniki is None, nie rysuj niczego.

    TODO:
    - Utwórz kopię obrazu
    - Jeśli obiekt został zlokalizowany, narysuj wielokąt
    - Jeśli obiekt nie został wykryty, pozostaw obraz bez zaznaczenia
    - Zwróć obraz wynikowy
    """
    wynik = obraz_bgr.copy()
    if narozniki is not None:
        cv2.polylines(wynik, [np.int32(narozniki)], True, (0, 0, 255), 3, cv2.LINE_8)
    return wynik


def narysuj_dopasowania(
    obraz_wzorca,
    punkty_wzorca,
    obraz_testowy,
    punkty_testowe,
    dopasowania,
    maks_liczba: int = 50
):
    """
    Tworzy wizualizację dopasowanych punktów.

    TODO:
    - Wybierz ograniczoną liczbę dopasowań
    - Użyj cv2.drawMatches(...)
    - Zwróć obraz wizualizacji
    """
    wybrane = dopasowania[:maks_liczba]
    return cv2.drawMatches(
        obraz_wzorca, punkty_wzorca,
        obraz_testowy, punkty_testowe,
        wybrane, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )


# ============================================================
# Część 1 i 2: obraz wzorcowy + obraz testowy
# ============================================================

def przetworz_obraz(referencja: str, obraz_testowy: str, metoda: str):
    """
    Etap ćwiczenia:
    - wczytaj obraz wzorcowy
    - wczytaj obraz testowy
    - wyznacz deskryptory
    - znajdź obiekt
    """

    obraz_wzorca_bgr = cv2.imread(referencja)
    obraz_testowy_bgr = cv2.imread(obraz_testowy)

    if obraz_wzorca_bgr is None:
        print(f"ERROR: Cannot open reference image: {referencja}", file=sys.stderr)
        return

    if obraz_testowy_bgr is None:
        print(f"ERROR: Cannot open test image: {obraz_testowy}", file=sys.stderr)
        return

    obraz_wzorca_szary = cv2.cvtColor(obraz_wzorca_bgr, cv2.COLOR_BGR2GRAY)
    obraz_testowy_szary = cv2.cvtColor(obraz_testowy_bgr, cv2.COLOR_BGR2GRAY)

    detektor = utworz_detektor(metoda)
    matcher = utworz_matcher(metoda)

    punkty_wzorca, deskryptory_wzorca = wyznacz_cechy(obraz_wzorca_szary, detektor)
    punkty_testowe, deskryptory_testowe = wyznacz_cechy(obraz_testowy_szary, detektor)

    dobre_dopasowania = dopasuj_deskryptory(deskryptory_wzorca, deskryptory_testowe, matcher)

    narozniki, maska_inlierow = zlokalizuj_obiekt(
        punkty_wzorca,
        punkty_testowe,
        dobre_dopasowania,
        obraz_wzorca_szary.shape
    )

    wykryto = narozniki is not None
    inlierow = int(np.sum(maska_inlierow)) if maska_inlierow is not None else 0
    nazwa_ref = os.path.basename(referencja)
    nazwa_test = os.path.basename(obraz_testowy)

    obraz_wynikowy = narysuj_obiekt(obraz_testowy_bgr, narozniki)
    obraz_dopasowan = narysuj_dopasowania(
        obraz_wzorca_bgr,
        punkty_wzorca,
        obraz_testowy_bgr,
        punkty_testowe,
        dobre_dopasowania
    )

    # TODO 6 — skalowanie do mozaiki
    PANEL_H = 600

    def skaluj(img, h):
        wsp = h / img.shape[0]
        return cv2.resize(img, (int(img.shape[1] * wsp), h))

    panel_wzorzec  = skaluj(obraz_wzorca_bgr, PANEL_H)
    panel_wynikowy = skaluj(obraz_wynikowy,   PANEL_H)

    # Podpisy paneli górnych
    pasek_info(panel_wzorzec, [
        f"REFERENCE: {nazwa_ref}",
        f"Method: {metoda}  |  Keypoints: {len(punkty_wzorca)}",
    ])
    status_txt = "DETECTED" if wykryto else "NOT DETECTED"
    kolor_status = ZIELONY if wykryto else CZERWONY
    pasek_info(panel_wynikowy, [
        f"RESULT: {nazwa_test}  [{status_txt}]",
        f"Matches: {len(dobre_dopasowania)}  |  Inliers: {inlierow}",
    ], kolor=kolor_status)

    gora = np.hstack([panel_wzorzec, panel_wynikowy])

    szerokosc_mozaiki = gora.shape[1]
    wsp_dol = szerokosc_mozaiki / obraz_dopasowan.shape[1]
    h_dol = int(obraz_dopasowan.shape[0] * wsp_dol)
    panel_dopasowania = cv2.resize(obraz_dopasowan, (szerokosc_mozaiki, h_dol))
    pasek_info(panel_dopasowania, [
        f"FEATURE MATCHES: {nazwa_ref}  ->  {nazwa_test}",
        f"Method: {metoda}  |  Shown: {min(len(dobre_dopasowania), 50)} / {len(dobre_dopasowania)} matches",
    ])

    mozaika = np.vstack([gora, panel_dopasowania])

    cv2.imshow("LAB3 - Feature Descriptors", mozaika)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def przetworz_wideo(referencje: list, plik_wideo: str, metoda: str):
    """
    Etap ćwiczenia:
    - wczytaj wzorce (jedna lub więcej referencji)
    - dla każdej klatki filmu:
        * wyznacz cechy
        * dopasuj do każdego wzorca, wybierz najlepszy wynik
        * spróbuj zlokalizować obiekt
        * narysuj wynik tylko wtedy, gdy obiekt został wykryty

    UWAGA:
    - Na części klatek obiekt może nie być obecny.
    - W takiej sytuacji nie należy rysować obramowania obiektu.
    """

    cap = cv2.VideoCapture(plik_wideo)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video file: {plik_wideo}", file=sys.stderr)
        return

    #
    SZEROKOSC_ROBOCZA = 960

    detektor = utworz_detektor(metoda)
    matcher = utworz_matcher(metoda)

    # Wczytaj i przetwórz
    wzorce = []
    for sciezka in referencje:
        bgr = cv2.imread(sciezka)
        if bgr is None:
            print(f"WARNING: Cannot open reference: {sciezka}", file=sys.stderr)
            continue
        wsp = SZEROKOSC_ROBOCZA / bgr.shape[1]
        maly = cv2.resize(bgr, (SZEROKOSC_ROBOCZA, int(bgr.shape[0] * wsp)))
        szary = cv2.cvtColor(maly, cv2.COLOR_BGR2GRAY)
        kp, desc = wyznacz_cechy(szary, detektor)
        wzorce.append((kp, desc, szary.shape))
        print(f"Loaded reference: {sciezka} ({len(kp)} keypoints)")

    if not wzorce:
        print("ERROR: No valid reference images.", file=sys.stderr)
        cap.release()
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    czas_klatki = 1.0 / fps if fps and fps > 1 else 1.0 / 25

    cv2.namedWindow("Object tracking", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Object tracking", 960, 540)

    ostatni_wynik = None
    while True:
        t_start = time.time()

        poprawnie, klatka = cap.read()
        if not poprawnie:
            break

        # skaluj klatkę do szerokości roboczej
        wsp_klatki = SZEROKOSC_ROBOCZA / klatka.shape[1]
        klatka_mala = cv2.resize(klatka, (
            SZEROKOSC_ROBOCZA,
            int(klatka.shape[0] * wsp_klatki)
        ))
        klatka_szara = cv2.cvtColor(klatka_mala, cv2.COLOR_BGR2GRAY)

        punkty_klatki, deskryptory_klatki = wyznacz_cechy(klatka_szara, detektor)

        # spróbuj każdy wzorzec — wybierz ten z największą liczbą inlierów
        najlepsze_narozniki = None
        najlepsze_dopasowania = []
        najlepsze_inliery = 0

        for kp_wz, desc_wz, ksztalt_wz in wzorce:
            dobre = dopasuj_deskryptory(desc_wz, deskryptory_klatki, matcher)
            nar, maska = zlokalizuj_obiekt(kp_wz, punkty_klatki, dobre, ksztalt_wz)
            if nar is not None:
                inliery = int(np.sum(maska))
                if inliery > najlepsze_inliery:
                    najlepsze_narozniki = nar
                    najlepsze_dopasowania = dobre
                    najlepsze_inliery = inliery
            elif len(dobre) > len(najlepsze_dopasowania) and najlepsze_narozniki is None:
                najlepsze_dopasowania = dobre

        wynik = narysuj_obiekt(klatka_mala, najlepsze_narozniki)

        # TODO 7
        wykryto = najlepsze_narozniki is not None
        status_txt = "DETECTED" if wykryto else "NOT DETECTED"
        kolor_status = ZIELONY if wykryto else CZERWONY
        pasek_info(wynik, [
            f"Method: {metoda}  |  References: {len(wzorce)}",
            f"Matches: {len(najlepsze_dopasowania)}  |  {status_txt}",
        ], kolor=kolor_status)

        cv2.imshow("Object tracking", wynik)
        ostatni_wynik = wynik

        # Właściwe opóźnienie: odejmij czas przetwarzania od czasu klatki
        elapsed = time.time() - t_start
        pozostalo_ms = max(1, int((czas_klatki - elapsed) * 1000))
        klawisz = cv2.waitKey(pozostalo_ms) & 0xFF
        if klawisz in (ord("q"), 27):
            break

    cap.release()

    # Pokaż ostatnią klatkę — czekaj na klawisz
    if ostatni_wynik is not None:
        tekst(ostatni_wynik, "End of video  [q / ESC = close]",
              (10, ostatni_wynik.shape[0] - 15), 0.6, BIALY, 1)
        cv2.imshow("Object tracking", ostatni_wynik)
        while True:
            klawisz = cv2.waitKey(100) & 0xFF
            if klawisz in (ord("q"), 27):
                break

    cv2.destroyAllWindows()


# ============================================================
# Funkcja główna
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="LAB3 - wersja ćwiczeniowa: deskryptory")
    parser.add_argument("--reference", required=True, nargs="+",
                        help="Ścieżki do obrazów wzorcowych, np. saw1.jpg saw2.jpg saw3.jpg saw4.jpg")
    parser.add_argument("--image", help="Ścieżka do obrazu testowego")
    parser.add_argument("--video", help="Ścieżka do pliku wideo, np. sawmovie.mp4")
    parser.add_argument("--method", default="ORB", help="Metoda deskryptorów: ORB, BRISK, SIFT")

    args = parser.parse_args()

    if args.image is None and args.video is None:
        print("ERROR: Provide --image or --video", file=sys.stderr)
        return 1

    if args.image is not None:
        # Dla trybu obraz użyj pierwszego wzorca
        przetworz_obraz(args.reference[0], args.image, args.method)

    if args.video is not None:
        przetworz_wideo(args.reference, args.video, args.method) # można podać wiele

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



