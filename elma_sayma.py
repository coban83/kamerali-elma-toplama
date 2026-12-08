# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 15:27:57 2026

@author: coban
"""

import random
import sys
import cv2
import numpy as np
import pygame

try:
    import mediapipe as mp
except ImportError:
    mp = None


def elma_ciz(yuzey, merkez_x, merkez_y, yaricap):
    """Kamera görüntüsü üzerinde net seçilen bir elma çizer."""
    sol_x = merkez_x - int(yaricap * 0.25)
    sag_x = merkez_x + int(yaricap * 0.25)

    pygame.draw.circle(yuzey, (220, 38, 38), (sol_x, merkez_y), yaricap)
    pygame.draw.circle(yuzey, (239, 68, 68), (sag_x, merkez_y), yaricap)

    parlama_pos = (merkez_x - int(yaricap * 0.45), merkez_y - int(yaricap * 0.35))
    pygame.draw.circle(yuzey, (254, 202, 202), parlama_pos, max(4, yaricap // 5))

    sap_baslangic = (merkez_x, merkez_y - yaricap + 4)
    sap_bitis = (merkez_x + 4, merkez_y - yaricap - 14)
    pygame.draw.line(yuzey, (101, 67, 33), sap_baslangic, sap_bitis, 6)

    yaprak_rect = pygame.Rect(merkez_x + 2, merkez_y - yaricap - 16, 22, 12)
    pygame.draw.ellipse(yuzey, (34, 197, 94), yaprak_rect)


class Elma:
    def __init__(self, genislik, yukseklik, ust_sinir=90):
        self.genislik = genislik
        self.yukseklik = yukseklik
        self.ust_sinir = ust_sinir
        self.yaricap = random.randint(44, 54)
        self.yeni_konum()

    def yeni_konum(self):
        self.x = float(
            random.randint(self.yaricap + 25, max(self.yaricap + 30, self.genislik - self.yaricap - 25))
        )
        self.y = float(
            random.randint(self.ust_sinir + self.yaricap + 15, max(self.ust_sinir + self.yaricap + 20, self.yukseklik - self.yaricap - 25))
        )
        aci = random.uniform(0, 2 * 3.14159265)
        hiz = random.uniform(40.0, 75.0)
        self.vx = hiz * pygame.math.Vector2(1, 0).rotate_rad(aci).x
        self.vy = hiz * pygame.math.Vector2(1, 0).rotate_rad(aci).y

    def guncelle(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt

        if self.x - self.yaricap < 12:
            self.x = 12 + self.yaricap
            self.vx = abs(self.vx)
        elif self.x + self.yaricap > self.genislik - 12:
            self.x = self.genislik - 12 - self.yaricap
            self.vx = -abs(self.vx)

        if self.y - self.yaricap < self.ust_sinir:
            self.y = self.ust_sinir + self.yaricap
            self.vy = abs(self.vy)
        elif self.y + self.yaricap > self.yukseklik - 12:
            self.y = self.yukseklik - 12 - self.yaricap
            self.vy = -abs(self.vy)

    def parmak_degdi_mi(self, parmak_pos):
        if parmak_pos is None:
            return False
        dx = parmak_pos[0] - self.x
        dy = parmak_pos[1] - self.y
        etkili_yaricap = self.yaricap + 18
        return (dx * dx + dy * dy) <= (etkili_yaricap * etkili_yaricap)

    def ciz(self, yuzey):
        elma_ciz(yuzey, int(self.x), int(self.y), self.yaricap)


class ParmakTakipci:
    """mp.solutions varsa MediaPipe kullanir, yoksa OpenCV kontur/tepe noktasi takibine gecer."""

    def __init__(self):
        self.mp_hands_mod = None
        self.eller = None
        self.mod_adi = "OpenCV Yedek Takip"

        if mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self.mp_hands_mod = mp.solutions.hands
            self.eller = self.mp_hands_mod.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.5,
            )
            self.mod_adi = "MediaPipe Hands"

    def bul(self, ayna_bgr, genislik, yukseklik):
        parmak_uclar = []

        if self.eller is not None:
            ayna_rgb = cv2.cvtColor(ayna_bgr, cv2.COLOR_BGR2RGB)
            sonuc = self.eller.process(ayna_rgb)
            if sonuc.multi_hand_landmarks:
                for el_isaretleri in sonuc.multi_hand_landmarks:
                    isaret_ucu = el_isaretleri.landmark[8]
                    px = int(isaret_ucu.x * genislik)
                    py = int(isaret_ucu.y * yukseklik)
                    parmak_uclar.append((px, py))
            return parmak_uclar

        # Yedek mod: YCrCb renk uzayinda ten/el bolgesinin en ust noktasini (parmak ucu) bulur
        ycrcb = cv2.cvtColor(ayna_bgr, cv2.COLOR_BGR2YCrCb)
        alt_sinir = np.array([0, 133, 77], dtype=np.uint8)
        ust_sinir = np.array([255, 173, 127], dtype=np.uint8)
        maske = cv2.inRange(ycrcb, alt_sinir, ust_sinir)

        cekirdek = np.ones((5, 5), np.uint8)
        maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek, iterations=1)
        maske = cv2.dilate(maske, cekirdek, iterations=2)

        konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if konturlar:
            en_buyuk = max(konturlar, key=cv2.contourArea)
            if cv2.contourArea(en_buyuk) > 3500:
                tepe_nokta = tuple(en_buyuk[en_buyuk[:, :, 1].argmin()][0])
                kare_y, kare_x = ayna_bgr.shape[:2]
                px = int((tepe_nokta[0] / max(1, kare_x)) * genislik)
                py = int((tepe_nokta[1] / max(1, kare_y)) * yukseklik)
                parmak_uclar.append((px, py))

        return parmak_uclar

    def kapat(self):
        if self.eller is not None:
            self.eller.close()


def kareyi_pygame_yuzeyine_cevir(ayna_bgr, hedef_genislik, hedef_yukseklik):
    yeniden_boyutlu = cv2.resize(ayna_bgr, (hedef_genislik, hedef_yukseklik), interpolation=cv2.INTER_LINEAR)
    rgb_kare = cv2.cvtColor(yeniden_boyutlu, cv2.COLOR_BGR2RGB)
    return pygame.surfarray.make_surface(np.transpose(rgb_kare, (1, 0, 2)))


def main():
    kamera = cv2.VideoCapture(0)
    if not kamera.isOpened():
        print("Hata: Bilgisayar kamerasi acilamadi.")
        sys.exit(1)

    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    takipci = ParmakTakipci()

    pygame.init()
    pygame.display.set_caption(f"Kamerali Parmakla Elma Toplama ({takipci.mod_adi})")

    genislik, yukseklik = 1024, 640
    ekran = pygame.display.set_mode((genislik, yukseklik), pygame.RESIZABLE)
    saat = pygame.time.Clock()

    yazi_buyuk = pygame.font.SysFont("arial", 38, bold=True)
    yazi_kucuk = pygame.font.SysFont("arial", 19, bold=True)

    puan = 0
    ust_panel_yukseklik = 80
    elmalar = [Elma(genislik, yukseklik, ust_panel_yukseklik) for _ in range(5)]

    toplama_bekleme = 0.0
    efekt_merkez = None
    efekt_sayac = 0.0

    calisiyor = True
    while calisiyor:
        dt = min(saat.tick(30) / 1000.0, 0.05)

        for olay in pygame.event.get():
            if olay.type == pygame.QUIT:
                calisiyor = False
            elif olay.type == pygame.KEYDOWN:
                if olay.key == pygame.K_ESCAPE:
                    calisiyor = False
                elif olay.key == pygame.K_r:
                    puan = 0
            elif olay.type == pygame.VIDEORESIZE:
                genislik, yukseklik = max(640, olay.w), max(480, olay.h)
                ekran = pygame.display.set_mode((genislik, yukseklik), pygame.RESIZABLE)
                for elma in elmalar:
                    elma.genislik = genislik
                    elma.yukseklik = yukseklik
                    elma.yeni_konum()

        okundu, kare = kamera.read()
        if not okundu or kare is None:
            continue

        ayna_bgr = cv2.flip(kare, 1)
        parmak_uclar = takipci.bul(ayna_bgr, genislik, yukseklik)

        for elma in elmalar:
            elma.guncelle(dt)

        if toplama_bekleme > 0:
            toplama_bekleme = max(0.0, toplama_bekleme - dt)

        if efekt_sayac > 0:
            efekt_sayac = max(0.0, efekt_sayac - dt)
            if efekt_sayac == 0:
                efekt_merkez = None

        if toplama_bekleme == 0.0:
            dokunan_elma = None
            for parmak_pos in parmak_uclar:
                for elma in elmalar:
                    if elma.parmak_degdi_mi(parmak_pos):
                        dokunan_elma = elma
                        break
                if dokunan_elma is not None:
                    break

            if dokunan_elma is not None:
                puan += 1
                toplama_bekleme = 0.25
                efekt_merkez = (int(dokunan_elma.x), int(dokunan_elma.y))
                efekt_sayac = 0.30
                dokunan_elma.yeni_konum()

        kamera_yuzeyi = kareyi_pygame_yuzeyine_cevir(ayna_bgr, genislik, yukseklik)
        ekran.blit(kamera_yuzeyi, (0, 0))

        panel_yuzey = pygame.Surface((genislik, ust_panel_yukseklik), pygame.SRCALPHA)
        panel_yuzey.fill((255, 255, 255, 215))
        ekran.blit(panel_yuzey, (0, 0))
        pygame.draw.line(ekran, (34, 197, 94), (0, ust_panel_yukseklik), (genislik, ust_panel_yukseklik), 3)

        puan_metni = yazi_buyuk.render(f"Toplanan Elma: {puan}", True, (21, 128, 61))
        ekran.blit(puan_metni, (24, 18))

        durum_metni = yazi_kucuk.render(
            f"[{takipci.mod_adi}] Parmagi elmaya dokundur | R: Sifirla | ESC: Cikis",
            True,
            (31, 41, 55),
        )
        ekran.blit(durum_metni, (genislik - durum_metni.get_width() - 24, 28))

        for elma in elmalar:
            elma.ciz(ekran)

        if efekt_merkez is not None:
            pygame.draw.circle(ekran, (250, 204, 21), efekt_merkez, 62, 6)

        for px, py in parmak_uclar:
            pygame.draw.circle(ekran, (250, 204, 21), (px, py), 16, 4)
            pygame.draw.circle(ekran, (239, 68, 68), (px, py), 6)

        pygame.display.flip()

    takipci.kapat()
    kamera.release()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()