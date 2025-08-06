import cv2
import mediapipe as mp
import numpy as np
import time
import sys


class HandTracker:
    def __init__(self, mode=False, max_hands=2, detection_con=0.5, track_con=0.5):
        """
        Inisialisasi hand tracker dengan parameter yang dapat disesuaikan
        :param mode: Mode statis gambar (False untuk video)
        :param max_hands: Jumlah maksimal tangan yang dideteksi
        :param detection_con: Threshold deteksi (0-1)
        :param track_con: Threshold tracking (0-1)
        """
        self.mode = mode
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.track_con = track_con

        # Inisialisasi mediapipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_con,
            min_tracking_confidence=self.track_con,
        )

        self.mp_draw = mp.solutions.drawing_utils
        self.tip_ids = [4, 8, 12, 16, 20]  # ID ujung jari (ibu jari hingga kelingking)

    def find_hands(self, img, draw=True):
        """
        Mendeteksi tangan dalam gambar
        :param img: Gambar input (BGR)
        :param draw: Flag untuk menggambar landmark
        :return: Gambar dengan landmark (jika draw=True)
        """
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)

        if self.results.multi_hand_landmarks and draw:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(
                        color=(121, 22, 76), thickness=2, circle_radius=4
                    ),
                    self.mp_draw.DrawingSpec(
                        color=(250, 44, 250), thickness=2, circle_radius=2
                    ),
                )

        return img

    def find_position(self, img, hand_no=0, draw=True):
        """
        Mendapatkan posisi landmark tangan dengan bounding box
        :param img: Gambar input
        :param hand_no: ID tangan (default 0 untuk tangan pertama)
        :param draw: Flag untuk menggambar bounding box dan info
        :return: List landmark positions dan bounding box
        """
        self.landmark_list = []
        bbox = []

        if self.results.multi_hand_landmarks:
            my_hand = self.results.multi_hand_landmarks[hand_no]

            # Dapatkan semua landmark dan konversi ke koordinat pixel
            for id, landmark in enumerate(my_hand.landmark):
                h, w, c = img.shape
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                self.landmark_list.append([id, cx, cy])

                if draw and id in self.tip_ids:  # Hanya gambar ujung jari
                    cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)

            # Buat bounding box yang lebih akurat
            x_list = [lm[1] for lm in self.landmark_list]
            y_list = [lm[2] for lm in self.landmark_list]
            x_min, x_max = min(x_list), max(x_list)
            y_min, y_max = min(y_list), max(y_list)
            bbox = x_min, y_min, x_max, y_max

            if draw:
                # Gambar bounding box dengan padding
                padding = 20
                cv2.rectangle(
                    img,
                    (x_min - padding, y_min - padding),
                    (x_max + padding, y_max + padding),
                    (0, 255, 0),
                    2,
                )

                # Tentukan tangan kiri atau kanan dengan teks yang lebih jelas
                if self.results.multi_handedness:
                    handedness = (
                        self.results.multi_handedness[hand_no].classification[0].label
                    )
                    cv2.putText(
                        img,
                        f"{handedness} Hand",
                        (x_min - padding, y_min - padding - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )

        return self.landmark_list, bbox

    def fingers_up(self):
        """
        Menentukan jari-jari yang terangkat dengan logika yang lebih akurat
        :return: List status jari [ibu jari, telunjuk, tengah, manis, kelingking]
                1 = terangkat, 0 = tidak terangkat
        """
        fingers = []

        # Ibu jari - periksa posisi X relatif terhadap sendi bawah
        if len(self.landmark_list) >= self.tip_ids[0] + 1:
            thumb_tip = self.landmark_list[self.tip_ids[0]]
            thumb_ip = self.landmark_list[self.tip_ids[0] - 1]
            if thumb_tip[1] > thumb_ip[1]:  # Untuk tangan kanan
                fingers.append(1 if thumb_tip[1] > thumb_ip[1] + 30 else 0)
            else:  # Untuk tangan kiri
                fingers.append(1 if thumb_tip[1] < thumb_ip[1] - 30 else 0)
        else:
            fingers.append(0)

        # 4 Jari lainnya - periksa posisi Y relatif terhadap sendi kedua
        for id in range(1, 5):
            if len(self.landmark_list) >= self.tip_ids[id] + 1:
                finger_tip = self.landmark_list[self.tip_ids[id]]
                finger_dip = self.landmark_list[self.tip_ids[id] - 2]
                fingers.append(1 if finger_tip[2] < finger_dip[2] else 0)
            else:
                fingers.append(0)

        return fingers

    def get_distance(self, p1, p2, img=None, draw=True, color=(255, 0, 255), scale=15):
        """
        Menghitung jarak antara dua landmark dengan visualisasi yang lebih baik
        :param p1: ID landmark pertama
        :param p2: ID landmark kedua
        :param img: Gambar untuk menggambar (opsional)
        :param draw: Flag untuk menggambar garis dan lingkaran
        :param color: Warna garis
        :param scale: Skala lingkaran
        :return: Jarak antara landmark, gambar (jika draw=True), dan info posisi
        """
        if len(self.landmark_list) > max(p1, p2):
            x1, y1 = self.landmark_list[p1][1], self.landmark_list[p1][2]
            x2, y2 = self.landmark_list[p2][1], self.landmark_list[p2][2]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if draw and img is not None:
                # Gambar garis dengan efek bayangan
                cv2.line(img, (x1, y1), (x2, y2), (0, 0, 0), scale // 3 + 3)
                cv2.line(img, (x1, y1), (x2, y2), color, scale // 3)

                # Gambar lingkaran dengan efek 3D
                for x, y in [(x1, y1), (x2, y2), (cx, cy)]:
                    cv2.circle(img, (x, y), scale, (0, 0, 0), cv2.FILLED)
                    cv2.circle(img, (x, y), scale - 2, color, cv2.FILLED)

            length = np.hypot(x2 - x1, y2 - y1)
            return length, img, [x1, y1, x2, y2, cx, cy]
        return 0, img, [0, 0, 0, 0, 0, 0]


def initialize_camera(camera_index=0):
    """
    Inisialisasi kamera dengan penanganan error yang lebih baik
    :param camera_index: Indeks kamera yang akan dicoba
    :return: Objek kamera yang berhasil diinisialisasi
    """
    # Coba berbagai backend OpenCV
    backends = [
        cv2.CAP_DSHOW,  # Windows
        cv2.CAP_V4L2,  # Linux
        cv2.CAP_AVFOUNDATION,  # Mac
        cv2.CAP_ANY,
    ]

    for backend in backends:
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            print(f"Berhasil membuka kamera dengan backend {backend}")
            return cap
        cap.release()

    # Jika semua backend gagal
    print("Error: Tidak dapat membuka kamera dengan backend apapun")
    return None


def main():
    # Inisialisasi kamera dengan penanganan error
    cap = initialize_camera(0)

    if cap is None:
        print("Tidak ada kamera yang tersedia. Mencoba kamera alternatif...")
        for i in range(1, 3):  # Coba indeks kamera 1 dan 2
            cap = initialize_camera(i)
            if cap is not None:
                break

        if cap is None:
            print("Error: Tidak dapat menemukan kamera yang bekerja")
            sys.exit(1)

    # Set resolusi yang optimal
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Inisialisasi hand tracker dengan parameter yang lebih sensitif
    tracker = HandTracker(mode=False, max_hands=2, detection_con=0.8, track_con=0.8)

    # Variabel untuk FPS
    p_time = 0
    c_time = 0

    while True:
        success, img = cap.read()
        if not success:
            print("Warning: Gagal membaca frame dari kamera")
            continue

        # Flip horizontal untuk mirror effect
        img = cv2.flip(img, 1)

        # Deteksi tangan
        img = tracker.find_hands(img)
        landmark_list, bbox = tracker.find_position(img, draw=True)

        # Hitung dan tampilkan FPS
        c_time = time.time()
        fps = 1 / (c_time - p_time)
        p_time = c_time
        cv2.putText(
            img,
            f"FPS: {int(fps)}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2,
        )

        # Jika tangan terdeteksi
        if landmark_list:
            # Deteksi jari yang terangkat
            fingers = tracker.fingers_up()
            finger_count = fingers.count(1)

            # Tampilkan jumlah jari dengan visual yang lebih baik
            cv2.putText(
                img,
                f"Jari Terangkat: {finger_count}",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            # Hitung jarak antara ibu jari dan telunjuk jika keduanya terangkat
            if len(fingers) > 1 and fingers[1] == 1:  # Jika telunjuk terangkat
                length, img, _ = tracker.get_distance(4, 8, img, scale=10)
                cv2.putText(
                    img,
                    f"Jarak: {int(length)}px",
                    (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 255),
                    2,
                )

                # Contoh aplikasi: kontrol volume berdasarkan jarak
                vol = np.interp(length, [30, 200], [0, 100])
                cv2.putText(
                    img,
                    f"Volume: {int(vol)}%",
                    (10, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2,
                )

        # Tampilkan gambar
        cv2.imshow("Hand Tracking - Tekan Q untuk keluar", img)

        # Keluar dengan tombol Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Bersihkan resources
    cap.release()
    cv2.destroyAllWindows()
    print("Aplikasi ditutup")


if __name__ == "__main__":
    main()
