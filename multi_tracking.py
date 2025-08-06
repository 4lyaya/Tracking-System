import cv2
import mediapipe as mp
import numpy as np
import time


class MultiTracker:
    def __init__(self):
        """Inisialisasi model untuk deteksi wajah dan tangan"""
        # Inisialisasi model MediaPipe
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # Model deteksi wajah
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1,  # 0 untuk jarak dekat, 1 untuk jarak menengah/jauh
            min_detection_confidence=0.5,
        )

        # Model deteksi tangan
        self.hands = self.mp_hands.Hands(
            model_complexity=1,  # 0 untuk performa, 1 untuk keseimbangan, 2 untuk akurasi tinggi
            max_num_hands=2,  # Maksimal 2 tangan
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )

        # Warna untuk visualisasi
        self.colors = {
            "face": (0, 255, 0),  # Hijau untuk wajah
            "left_hand": (0, 0, 255),  # Merah untuk tangan kiri
            "right_hand": (255, 0, 0),  # Biru untuk tangan kanan
        }

    def process(self, image):
        """Proses frame untuk deteksi wajah dan tangan"""
        # Konversi BGR ke RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Variabel untuk menyimpan hasil
        results = {"faces": [], "hands": []}

        # Deteksi wajah
        face_results = self.face_detection.process(image_rgb)
        if face_results.detections:
            for detection in face_results.detections:
                # Dapatkan bounding box wajah
                bbox = detection.location_data.relative_bounding_box
                ih, iw, _ = image.shape
                x, y, w, h = (
                    int(bbox.xmin * iw),
                    int(bbox.ymin * ih),
                    int(bbox.width * iw),
                    int(bbox.height * ih),
                )

                # Simpan hasil deteksi wajah
                results["faces"].append(
                    {
                        "bbox": (x, y, w, h),
                        "score": detection.score[0],
                        "keypoints": detection.location_data.relative_keypoints,
                    }
                )

        # Deteksi tangan
        hand_results = self.hands.process(image_rgb)
        if hand_results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(
                hand_results.multi_hand_landmarks, hand_results.multi_handedness
            ):
                # Tentukan tangan kiri atau kanan
                hand_type = handedness.classification[0].label.lower()

                # Dapatkan semua landmark dan konversi ke koordinat pixel
                landmark_list = []
                for landmark in hand_landmarks.landmark:
                    h, w, _ = image.shape
                    cx, cy = int(landmark.x * w), int(landmark.y * h)
                    landmark_list.append((cx, cy))

                # Hitung bounding box
                x_coords = [lm[0] for lm in landmark_list]
                y_coords = [lm[1] for lm in landmark_list]
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)

                # Simpan hasil deteksi tangan
                results["hands"].append(
                    {
                        "type": hand_type,
                        "landmarks": landmark_list,
                        "bbox": (x_min, y_min, x_max - x_min, y_max - y_min),
                    }
                )

        return results

    def draw_results(self, image, results):
        """Gambar hasil deteksi pada frame"""
        # Gambar deteksi wajah
        for face in results["faces"]:
            x, y, w, h = face["bbox"]
            # Gambar bounding box wajah
            cv2.rectangle(image, (x, y), (x + w, y + h), self.colors["face"], 2)
            # Tulis skor deteksi
            cv2.putText(
                image,
                f"Face: {face['score']:.2f}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.colors["face"],
                1,
            )

            # Gambar keypoints wajah (mata, hidung, mulut)
            for kp in face["keypoints"]:
                kx, ky = int(kp.x * image.shape[1]), int(kp.y * image.shape[0])
                cv2.circle(image, (kx, ky), 3, self.colors["face"], -1)

        # Gambar deteksi tangan
        for hand in results["hands"]:
            color = self.colors[f"{hand['type']}_hand"]
            x, y, w, h = hand["bbox"]

            # Gambar bounding box tangan
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

            # Tulis jenis tangan
            cv2.putText(
                image,
                f"{hand['type'].title()} Hand",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

            # Gambar landmark tangan
            for landmark in hand["landmarks"]:
                cv2.circle(image, landmark, 3, color, -1)

            # Gambar koneksi antar landmark
            self.draw_hand_connections(image, hand["landmarks"], color)

        return image

    def draw_hand_connections(self, image, landmarks, color):
        """Gambar koneksi antar landmark tangan (versi sederhana)"""
        # Koneksi dasar antar jari
        connections = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),  # Ibu jari
            (0, 5),
            (5, 6),
            (6, 7),
            (7, 8),  # Telunjuk
            (0, 9),
            (9, 10),
            (10, 11),
            (11, 12),  # Jari tengah
            (0, 13),
            (13, 14),
            (14, 15),
            (15, 16),  # Jari manis
            (0, 17),
            (17, 18),
            (18, 19),
            (19, 20),  # Kelingking
        ]

        for start, end in connections:
            if start < len(landmarks) and end < len(landmarks):
                cv2.line(image, landmarks[start], landmarks[end], color, 2)


def main():
    # Inisialisasi kamera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Inisialisasi tracker
    tracker = MultiTracker()

    # Variabel FPS
    prev_time = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Tidak dapat membaca frame dari kamera")
            break

        # Flip horizontal untuk mirror effect
        frame = cv2.flip(frame, 1)

        # Proses deteksi
        results = tracker.process(frame)

        # Gambar hasil deteksi
        frame = tracker.draw_results(frame, results)

        # Hitung dan tampilkan FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        # Tampilkan jumlah deteksi
        cv2.putText(
            frame,
            f"Wajah: {len(results['faces'])} | Tangan: {len(results['hands'])}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        # Tampilkan frame
        cv2.imshow("Multi Tracking - Wajah dan 2 Tangan", frame)

        # Keluar dengan tombol 'q'
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Bersihkan resources
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
