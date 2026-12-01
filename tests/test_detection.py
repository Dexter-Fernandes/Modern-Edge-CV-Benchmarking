import tempfile
import unittest
from pathlib import Path

from edgecvbench import detection
from edgecvbench.detection import (
    LetterboxInfo,
    ScaleFillInfo,
    postprocess_rtdetr_output,
    postprocess_yolo_end2end_output,
    postprocess_yolo_output,
    preprocess_image,
    preprocess_rtdetr_image,
)


@unittest.skipIf(detection.cv2 is None or detection.np is None, "vision dependencies unavailable")
class DetectionPipelineTest(unittest.TestCase):
    def test_preprocess_image_returns_batch_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "image.jpg"
            image = detection.np.zeros((20, 40, 3), dtype=detection.np.uint8)
            detection.cv2.imwrite(str(image_path), image)

            tensor, info = preprocess_image(image_path, 640)

        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, detection.np.float32)
        self.assertEqual(info.original_width, 40)
        self.assertEqual(info.original_height, 20)

    def test_preprocess_rtdetr_image_returns_scale_fill_batch_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "image.jpg"
            image = detection.np.zeros((20, 40, 3), dtype=detection.np.uint8)
            detection.cv2.imwrite(str(image_path), image)

            tensor, info = preprocess_rtdetr_image(image_path, 640)

        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, detection.np.float32)
        self.assertEqual(info.original_width, 40)
        self.assertEqual(info.original_height, 20)
        self.assertEqual(info.input_size, 640)

    def test_postprocess_yolo_output_returns_coco_prediction(self) -> None:
        output = detection.np.zeros((1, 84, 1), dtype=detection.np.float32)
        output[0, 0, 0] = 320
        output[0, 1, 0] = 320
        output[0, 2, 0] = 64
        output[0, 3, 0] = 64
        output[0, 4, 0] = 0.9

        detections = postprocess_yolo_output(
            [output],
            LetterboxInfo(
                ratio=1.0,
                pad_x=0,
                pad_y=0,
                original_width=640,
                original_height=640,
                input_size=640,
            ),
            confidence_threshold=0.25,
            iou_threshold=0.7,
            max_detections=300,
        )

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["category_id"], 1)
        self.assertAlmostEqual(detections[0]["score"], 0.9, places=5)
        self.assertEqual(detections[0]["bbox"], [288.0, 288.0, 64.0, 64.0])

    def test_postprocess_yolo_xyxy_class_output_returns_coco_prediction(self) -> None:
        output = detection.np.array(
            [
                [
                    [10.0, 20.0, 50.0, 80.0, 0.9, 0.0],
                    [100.0, 120.0, 150.0, 180.0, 0.1, 2.0],
                ]
            ],
            dtype=detection.np.float32,
        )

        detections = postprocess_yolo_output(
            [output],
            LetterboxInfo(
                ratio=1.0,
                pad_x=0,
                pad_y=0,
                original_width=640,
                original_height=640,
                input_size=640,
            ),
            confidence_threshold=0.25,
            iou_threshold=0.7,
            max_detections=300,
        )

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["category_id"], 1)
        self.assertAlmostEqual(detections[0]["score"], 0.9, places=5)
        self.assertEqual(detections[0]["bbox"], [10.0, 20.0, 40.0, 60.0])

    def test_postprocess_yolo_end2end_output_returns_coco_prediction_without_nms(self) -> None:
        output = detection.np.array(
            [
                [
                    [10.0, 20.0, 50.0, 80.0, 0.9, 0.0],
                    [12.0, 22.0, 52.0, 82.0, 0.8, 0.0],
                ]
            ],
            dtype=detection.np.float32,
        )

        detections = postprocess_yolo_end2end_output(
            [output],
            LetterboxInfo(
                ratio=1.0,
                pad_x=0,
                pad_y=0,
                original_width=640,
                original_height=640,
                input_size=640,
            ),
            confidence_threshold=0.25,
            iou_threshold=0.7,
            max_detections=300,
        )

        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0]["category_id"], 1)
        self.assertEqual(detections[0]["bbox"], [10.0, 20.0, 40.0, 60.0])
        self.assertEqual(detections[1]["bbox"], [12.0, 22.0, 40.0, 60.0])

    def test_postprocess_yolo_end2end_output_filters_and_clips_predictions(self) -> None:
        output = detection.np.array(
            [
                [
                    [-5.0, -5.0, 30.0, 30.0, 0.9, 2.0],
                    [10.0, 10.0, 40.0, 40.0, 0.1, 0.0],
                    [10.0, 10.0, 40.0, 40.0, 0.8, 99.0],
                ]
            ],
            dtype=detection.np.float32,
        )

        detections = postprocess_yolo_end2end_output(
            [output],
            LetterboxInfo(
                ratio=1.0,
                pad_x=0,
                pad_y=0,
                original_width=20,
                original_height=20,
                input_size=640,
            ),
            confidence_threshold=0.25,
            iou_threshold=0.7,
            max_detections=300,
        )

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["category_id"], 3)
        self.assertAlmostEqual(detections[0]["score"], 0.9, places=5)
        self.assertEqual(detections[0]["bbox"], [0.0, 0.0, 20.0, 20.0])

    def test_postprocess_rtdetr_output_returns_coco_prediction(self) -> None:
        output = detection.np.array(
            [
                [
                    [0.5, 0.5, 0.2, 0.4, 0.9, 0.0],
                ]
            ],
            dtype=detection.np.float32,
        )

        detections = postprocess_rtdetr_output(
            [output],
            ScaleFillInfo(original_width=40, original_height=20, input_size=640),
            confidence_threshold=0.25,
            iou_threshold=0.7,
            max_detections=300,
        )

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["category_id"], 1)
        self.assertAlmostEqual(detections[0]["score"], 0.9, places=5)
        self.assertEqual(detections[0]["bbox"], [16.0, 6.0, 8.0, 8.0])

    def test_postprocess_rtdetr_output_filters_low_confidence_and_invalid_classes(self) -> None:
        output = detection.np.array(
            [
                [
                    [0.5, 0.5, 0.2, 0.2, 0.1, 0.0],
                    [0.5, 0.5, 0.2, 0.2, 0.9, 99.0],
                    [0.5, 0.5, 0.2, 0.2, 0.8, 2.0],
                ]
            ],
            dtype=detection.np.float32,
        )

        detections = postprocess_rtdetr_output(
            [output],
            ScaleFillInfo(original_width=20, original_height=20, input_size=640),
            confidence_threshold=0.25,
            iou_threshold=0.7,
            max_detections=300,
        )

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["category_id"], 3)
        self.assertAlmostEqual(detections[0]["score"], 0.8, places=5)

    def test_yolo_nms_is_class_aware_and_multi_label(self) -> None:
        import numpy as np

        # Two identical boxes: class 0 (person) and class 2 (car) both score high; same box, different classes.
        row = np.zeros(84, dtype=np.float32)
        row[:4] = [320, 320, 100, 100]
        row[4] = 0.9
        row[4 + 2] = 0.8
        info = LetterboxInfo(ratio=1.0, pad_x=0.0, pad_y=0.0, original_width=640, original_height=640, input_size=640)
        detections = postprocess_yolo_output(
            [row[:, None]], info, confidence_threshold=0.001, iou_threshold=0.7, max_detections=300
        )
        self.assertEqual(sorted(d["category_id"] for d in detections), [1, 3])


if __name__ == "__main__":
    unittest.main()
