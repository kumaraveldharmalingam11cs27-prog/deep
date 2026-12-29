from io import BytesIO
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.template.loader import render_to_string
from django.test import TestCase, override_settings
from PIL import Image
import torch

from .forms import VideoUploadForm
from .views import (
    FACE_FAKE_THRESHOLD_PERCENT,
    analyze_general_video_frames,
    analyze_video_frames,
    build_frame_dashboard,
    classify_general_image,
    classify_image,
    classify_images,
    combine_image_predictions,
    combine_model_predictions,
    combine_video_predictions,
    display_model_estimate,
    get_accurate_model,
    image_model_directory,
    sample_video_frames,
    uploaded_media_type,
)


class ModelSelectionTests(TestCase):
    def test_image_model_directory_can_be_configured_for_a_retrained_checkpoint(self):
        configured_directory = os.path.join("custom", "image_detector")
        with patch.dict(
            os.environ,
            {"DEEPFAKE_IMAGE_MODEL_DIR": configured_directory},
        ):
            self.assertEqual(image_model_directory(), configured_directory)

    @patch("ml_app.views.glob.glob", return_value=[])
    def test_returns_none_when_no_model_matches(self, _mock_glob):
        self.assertIsNone(get_accurate_model(10))

    @patch(
        "ml_app.views.glob.glob",
        return_value=[
            os.path.join("models", "model_9_acc_10_frames.pt"),
            os.path.join("models", "model_90_acc_10_frames.pt"),
        ],
    )
    def test_selects_highest_numeric_accuracy(self, _mock_glob):
        self.assertEqual(
            get_accurate_model(10),
            os.path.join("models", "model_90_acc_10_frames.pt"),
        )


class MediaUploadTests(TestCase):
    def test_upload_limit_is_1024_mb(self):
        from django.conf import settings

        self.assertEqual(int(settings.MAX_UPLOAD_SIZE), 1024 * 1024 * 1024)
        self.assertEqual(settings.FILE_UPLOAD_MAX_MEMORY_SIZE, 1024 * 1024 * 1024)
        self.assertEqual(settings.DATA_UPLOAD_MAX_MEMORY_SIZE, 1024 * 1024 * 1024)

    def test_video_and_image_extensions_are_recognized(self):
        self.assertEqual(uploaded_media_type("clip.MP4"), "video")
        self.assertEqual(uploaded_media_type("portrait.PNG"), "image")
        self.assertIsNone(uploaded_media_type("document.txt"))

    def test_file_picker_accepts_video_and_image_types(self):
        form = VideoUploadForm()
        self.assertEqual(
            form.fields["upload_video_file"].widget.attrs["accept"],
            "video/*,image/*",
        )

    def test_image_upload_uses_dedicated_image_classifier(self):
        image_bytes = BytesIO()
        Image.new("RGB", (16, 16), color=(30, 60, 90)).save(image_bytes, format="PNG")
        image_bytes.seek(0)
        image = SimpleUploadedFile(
            "portrait.png",
            image_bytes.read(),
            content_type="image/png",
        )

        with TemporaryDirectory() as project_dir:
            os.makedirs(os.path.join(project_dir, "uploaded_images"))
            with override_settings(PROJECT_DIR=project_dir):
                with patch("ml_app.views.general_image_model_available", return_value=False), patch(
                    "ml_app.views.image_model_available", return_value=True
                ), patch("ml_app.views.classify_image",
                    return_value={
                        "label": "REAL",
                        "confidence": 95.3,
                        "fake_probability": 4.7,
                        "face_count": 1,
                        "image_width": 16,
                        "image_height": 16,
                    },
                ) as classify_mock:
                    response = self.client.post(
                        "/",
                        {"upload_video_file": image},
                        follow=True,
                    )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "older ViT detector analyzes detected human faces only")
        self.assertContains(response, "Automated analysis report")
        self.assertContains(response, "16 x 16 pixels")
        self.assertContains(response, "Face-image fake probability")
        self.assertContains(response, "REAL")
        classify_mock.assert_called_once()

    def test_inconclusive_image_without_human_face_explains_detector_results(self):
        image_bytes = BytesIO()
        Image.new("RGB", (16, 16), color=(30, 60, 90)).save(image_bytes, format="PNG")
        image_bytes.seek(0)
        image = SimpleUploadedFile(
            "animal.png",
            image_bytes.read(),
            content_type="image/png",
        )

        with TemporaryDirectory() as project_dir:
            os.makedirs(os.path.join(project_dir, "uploaded_images"))
            with override_settings(PROJECT_DIR=project_dir):
                with patch(
                    "ml_app.views.general_image_model_available",
                    return_value=True,
                ), patch(
                    "ml_app.views.image_model_available",
                    return_value=True,
                ), patch(
                    "ml_app.views.classify_general_image",
                    return_value={
                        "label": "INCONCLUSIVE",
                        "synthetic_detected": False,
                        "synthetic_probability": 18.6,
                        "reason": "abstained",
                        "source_family": None,
                        "source_version": None,
                        "model_revision": "12",
                    },
                ), patch(
                    "ml_app.views.classify_image",
                    return_value={
                        "label": "INCONCLUSIVE",
                        "confidence": 0.0,
                        "fake_probability": None,
                        "face_count": 0,
                        "image_width": 16,
                        "image_height": 16,
                        "warning": "No human face was detected.",
                    },
                ):
                    response = self.client.post(
                        "/",
                        {"upload_video_file": image},
                        follow=True,
                    )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["output"], "INCONCLUSIVE")
        self.assertContains(
            response,
            "The available detectors did not reach a reliable consensus.",
        )
        self.assertContains(response, "No human face was detected")
        self.assertContains(
            response,
            "The full-image AI-source detector did not return a real/fake label",
        )
        self.assertNotContains(response, "face-only signal")

    def test_image_without_general_synthetic_signal_shows_tentative_real(self):
        image_bytes = BytesIO()
        Image.new("RGB", (16, 16), color=(30, 60, 90)).save(image_bytes, format="PNG")
        image_bytes.seek(0)
        image = SimpleUploadedFile(
            "portrait.png",
            image_bytes.read(),
            content_type="image/png",
        )

        with TemporaryDirectory() as project_dir:
            os.makedirs(os.path.join(project_dir, "uploaded_images"))
            with override_settings(PROJECT_DIR=project_dir):
                with patch(
                    "ml_app.views.general_image_model_available",
                    return_value=True,
                ), patch(
                    "ml_app.views.image_model_available",
                    return_value=True,
                ), patch(
                    "ml_app.views.classify_general_image",
                    return_value={
                        "label": "INCONCLUSIVE",
                        "synthetic_detected": False,
                        "synthetic_probability": 0.0,
                        "reason": "abstained",
                        "source_family": None,
                        "source_version": None,
                        "model_revision": "12",
                    },
                ), patch(
                    "ml_app.views.classify_image",
                    return_value={
                        "label": "FAKE",
                        "confidence": 80.0,
                        "fake_probability": 80.0,
                        "face_count": 1,
                        "image_width": 16,
                        "image_height": 16,
                    },
                ):
                    response = self.client.post(
                        "/",
                        {"upload_video_file": image},
                        follow=True,
                    )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Overall model estimate")
        self.assertContains(response, "Detector consensus")
        self.assertContains(response, "REAL")
        self.assertContains(response, "not proof")
        self.assertEqual(response.context["output"], "REAL")

    def test_general_image_detector_classifies_non_face_upload(self):
        image_bytes = BytesIO()
        Image.new("RGB", (300, 300), color=(30, 60, 90)).save(image_bytes, format="PNG")
        image_bytes.seek(0)
        image = SimpleUploadedFile(
            "graphic.png",
            image_bytes.read(),
            content_type="image/png",
        )
        general_result = {
            "label": "FAKE",
            "synthetic_detected": True,
            "synthetic_probability": 85.02,
            "reason": "classified",
            "source_family": "stable_diffusion",
            "source_version": "stable_diffusion:sd_1_4",
            "model_revision": "12",
        }

        with TemporaryDirectory() as project_dir:
            os.makedirs(os.path.join(project_dir, "uploaded_images"))
            with override_settings(PROJECT_DIR=project_dir):
                with patch(
                    "ml_app.views.general_image_model_available", return_value=True
                ), patch("ml_app.views.image_model_available", return_value=False), patch(
                    "ml_app.views.classify_general_image", return_value=general_result
                ) as classify_mock:
                    response = self.client.post(
                        "/",
                        {"upload_video_file": image},
                        follow=True,
                    )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Model estimate")
        self.assertContains(response, "FAKE")
        self.assertContains(response, "Synthetic probability")
        self.assertContains(response, "85.0%")
        self.assertContains(response, "stable_diffusion")
        self.assertContains(response, "publisher-reported")
        classify_mock.assert_called_once()

    def test_synthetic_detector_signal_is_not_vetoed_by_face_detector(self):
        image_bytes = BytesIO()
        Image.new("RGB", (300, 300), color=(30, 60, 90)).save(image_bytes, format="PNG")
        image_bytes.seek(0)
        image = SimpleUploadedFile(
            "portrait.png",
            image_bytes.read(),
            content_type="image/png",
        )

        with TemporaryDirectory() as project_dir:
            os.makedirs(os.path.join(project_dir, "uploaded_images"))
            with override_settings(PROJECT_DIR=project_dir):
                with patch(
                    "ml_app.views.general_image_model_available", return_value=True
                ), patch("ml_app.views.image_model_available", return_value=True), patch(
                    "ml_app.views.classify_general_image",
                    return_value={
                        "label": "FAKE",
                        "synthetic_detected": True,
                        "synthetic_probability": 85.0,
                        "reason": "classified",
                        "source_family": "stable_diffusion",
                        "source_version": None,
                        "model_revision": "12",
                    },
                ), patch(
                    "ml_app.views.classify_image",
                    return_value={
                        "label": "REAL",
                        "confidence": 95.0,
                        "fake_probability": 5.0,
                        "face_count": 1,
                        "image_width": 300,
                        "image_height": 300,
                    },
                ):
                    response = self.client.post(
                        "/",
                        {"upload_video_file": image},
                        follow=True,
                    )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "LIKELY FAKE")
        self.assertContains(
            response,
            "The face result does not rule out AI generation",
        )
        self.assertContains(response, "Face-image detector estimate")
        self.assertContains(response, "REAL")
        self.assertContains(response, "Synthetic probability")

    def test_other_image_detector_disagreement_remains_inconclusive(self):
        output, summary = combine_image_predictions(
            {"label": "REAL"},
            {"label": "FAKE"},
        )

        self.assertEqual(output, "INCONCLUSIVE")
        self.assertIn("detectors disagree", summary)

    def test_face_only_fake_with_no_general_synthetic_signal_is_tentative_real(self):
        output, summary = combine_image_predictions(
            {"label": "INCONCLUSIVE", "synthetic_detected": False},
            {"label": "FAKE"},
        )

        self.assertEqual(output, "REAL")
        self.assertIn("found no synthetic signal", summary)
        self.assertIn("not proof", summary)

    def test_face_fake_with_abstained_synthetic_signal_is_likely_fake(self):
        output, summary = combine_image_predictions(
            {"label": "INCONCLUSIVE", "synthetic_detected": True},
            {"label": "FAKE"},
        )

        self.assertEqual(output, "LIKELY FAKE")
        self.assertIn("general detector found a synthetic signal", summary)

    def test_abstained_general_detector_does_not_veto_face_real_estimate(self):
        output, summary = combine_image_predictions(
            {
                "label": "INCONCLUSIVE",
                "synthetic_detected": True,
            },
            {"label": "REAL"},
        )

        self.assertEqual(output, "REAL")
        self.assertIn("general AI-image detector abstained", summary)
        self.assertIn("tentative", summary)

    def test_general_image_detector_abstains_when_features_are_unavailable(self):
        detector_result = SimpleNamespace(
            reason="feature_unavailable",
            synthetic_detected=False,
            synthetic_probability=0.0,
            label="unknown",
            version_subfamily=None,
            model_revision="12",
        )
        with patch(
            "ml_app.views.load_general_image_detector"
        ) as detector_loader:
            detector_loader.return_value.classify.return_value = detector_result
            with patch(
                "ml_app.views.general_image_model_path",
                return_value="general-image-model.npz",
            ):
                result = classify_general_image("graphic.png")

        self.assertEqual(result["label"], "INCONCLUSIVE")
        self.assertEqual(result["reason"], "feature_unavailable")
        self.assertFalse(result["synthetic_detected"])

    def test_general_image_detector_abstention_is_not_mislabeled_real(self):
        detector_result = SimpleNamespace(
            reason="abstained",
            synthetic_detected=False,
            synthetic_probability=0.1241,
            label="unknown",
            version_subfamily=None,
            model_revision="12",
        )
        with patch("ml_app.views.load_general_image_detector") as detector_loader:
            detector_loader.return_value.classify.return_value = detector_result
            with patch(
                "ml_app.views.general_image_model_path",
                return_value="general-image-model.npz",
            ):
                result = classify_general_image("graphic.png")

        self.assertEqual(result["label"], "INCONCLUSIVE")
        self.assertEqual(result["reason"], "abstained")
        self.assertFalse(result["synthetic_detected"])

    def test_image_classifier_uses_image_model_labels_and_processor(self):
        class FakeProcessor:
            def __init__(self):
                self.image_size = None

            def __call__(self, images, return_tensors):
                self.image_sizes = [image.size for image in images]
                self.return_tensors = return_tensors
                return {"pixel_values": torch.zeros((len(images), 3, 224, 224))}

        class FakeModel:
            config = SimpleNamespace(id2label={0: "Real", 1: "Fake"})

            def __call__(self, **model_inputs):
                self.model_inputs = model_inputs
                return SimpleNamespace(logits=torch.tensor([[0.0, 2.0]]))

        processor = FakeProcessor()
        model = FakeModel()
        with TemporaryDirectory() as image_dir:
            image_path = os.path.join(image_dir, "portrait.png")
            Image.new("RGB", (16, 16), color=(30, 60, 90)).save(image_path)
            with patch(
                "ml_app.views.load_image_detector",
                return_value=(processor, model),
            ):
                prediction = classify_images([image_path])[0]

        self.assertEqual(prediction["label"], "FAKE")
        self.assertGreater(prediction["confidence"], 80)
        self.assertGreater(prediction["fake_probability"], 80)
        self.assertEqual(processor.image_sizes, [(16, 16)])
        self.assertEqual(processor.return_tensors, "pt")
        self.assertEqual(tuple(model.model_inputs["pixel_values"].shape), (1, 3, 224, 224))

    def test_image_classifier_does_not_flag_below_majority_fake_probability(self):
        class FakeProcessor:
            def __call__(self, images, return_tensors):
                return {"pixel_values": torch.zeros((len(images), 3, 224, 224))}

        class FakeModel:
            config = SimpleNamespace(id2label={0: "Real", 1: "Fake"})

            def __call__(self, **model_inputs):
                return SimpleNamespace(logits=torch.tensor([[0.4, 0.0]]))

        with TemporaryDirectory() as image_dir:
            image_path = os.path.join(image_dir, "portrait.png")
            Image.new("RGB", (16, 16), color=(30, 60, 90)).save(image_path)
            with patch(
                "ml_app.views.load_image_detector",
                return_value=(FakeProcessor(), FakeModel()),
            ):
                prediction = classify_images([image_path])[0]

        self.assertEqual(prediction["label"], "REAL")
        self.assertLess(prediction["fake_probability"], FACE_FAKE_THRESHOLD_PERCENT)

    def test_non_face_image_is_not_mislabeled_as_real(self):
        image_bytes = BytesIO()
        Image.new("RGB", (16, 16), color=(30, 60, 90)).save(image_bytes, format="PNG")

        with TemporaryDirectory() as image_dir:
            image_path = os.path.join(image_dir, "graphic.png")
            with open(image_path, "wb") as image_file:
                image_file.write(image_bytes.getvalue())

            with patch("ml_app.views.face_recognition.face_locations", return_value=[]), patch(
                "ml_app.views.classify_images"
            ) as mock_classify:
                result = classify_image(image_path)

        self.assertEqual(result["label"], "INCONCLUSIVE")
        self.assertIn("No human face was detected", result["warning"])
        mock_classify.assert_not_called()

    def test_face_image_uses_dedicated_classifier(self):
        expected = {"label": "FAKE", "confidence": 80, "fake_probability": 80}
        face_image_sizes = []

        def classify_faces(images):
            face_image_sizes.extend(image.size for image in images)
            return [expected]

        with TemporaryDirectory() as image_dir:
            image_path = os.path.join(image_dir, "portrait.png")
            Image.new("RGB", (32, 32), color=(30, 60, 90)).save(image_path)

            with patch(
                "ml_app.views.face_recognition.face_locations",
                return_value=[(2, 14, 14, 2)],
            ), patch(
                "ml_app.views.classify_image_batch",
                side_effect=classify_faces,
            ) as mock_classify:
                result = classify_image(image_path)

        self.assertEqual(result["label"], expected["label"])
        self.assertEqual(result["confidence"], expected["confidence"])
        self.assertEqual(result["fake_probability"], expected["fake_probability"])
        self.assertEqual(result["face_count"], 1)
        self.assertEqual(mock_classify.call_count, 1)
        self.assertEqual(len(face_image_sizes), 1)
        self.assertNotEqual(face_image_sizes[0], (32, 32))

    def test_face_image_averages_predictions_for_all_detected_faces(self):
        predictions = [
            {"label": "FAKE", "confidence": 80, "fake_probability": 80},
            {"label": "REAL", "confidence": 80, "fake_probability": 20},
        ]
        with TemporaryDirectory() as image_dir:
            image_path = os.path.join(image_dir, "portrait.png")
            Image.new("RGB", (32, 32), color=(30, 60, 90)).save(image_path)
            with patch(
                "ml_app.views.face_recognition.face_locations",
                return_value=[(2, 14, 14, 2), (18, 30, 30, 18)],
            ), patch(
                "ml_app.views.classify_image_batch",
                return_value=predictions,
            ) as mock_classify:
                result = classify_image(image_path)

        self.assertEqual(result["face_count"], 2)
        self.assertEqual(result["fake_probability"], 50)
        self.assertEqual(result["label"], "FAKE")
        self.assertEqual(len(mock_classify.call_args.args[0]), 2)
        for face_image in mock_classify.call_args.args[0]:
            face_image.close()

    def test_video_frames_are_sampled_across_the_full_clip(self):
        class FakeCapture:
            def __init__(self):
                self.frame_index = 0
                self.released = False

            def get(self, _property):
                return 10

            def read(self):
                if self.frame_index >= 10:
                    return False, None
                frame = torch.full((2, 2, 3), self.frame_index, dtype=torch.uint8).numpy()
                self.frame_index += 1
                return True, frame

            def release(self):
                self.released = True

        capture = FakeCapture()
        with patch("ml_app.views.cv2.VideoCapture", return_value=capture):
            frames = sample_video_frames("clip.mp4", 5)

        self.assertEqual([int(frame[0, 0, 0]) for frame in frames], [0, 2, 4, 6, 9])
        self.assertTrue(capture.released)

    def test_video_frame_ensemble_uses_sampled_frame_probabilities(self):
        frame_results = [
            {"label": "FAKE", "confidence": 90, "fake_probability": 80},
            {"label": "REAL", "confidence": 60, "fake_probability": 40},
            {"label": "FAKE", "confidence": 70, "fake_probability": 70},
            {"label": "REAL", "confidence": 60, "fake_probability": 30},
            {"label": "FAKE", "confidence": 80, "fake_probability": 60},
        ]
        with patch("ml_app.views.classify_images", return_value=frame_results) as mock_classify:
            result = analyze_video_frames(["frame_{0}.png".format(index) for index in range(10)])

        self.assertEqual(result["sample_count"], 5)
        self.assertEqual(result["prediction"], "FAKE")
        self.assertEqual(result["fake_probability"], 56)
        self.assertEqual(result["fake_frame_count"], 3)
        self.assertEqual(result["real_frame_count"], 2)
        self.assertEqual(result["min_fake_probability"], 30)
        self.assertEqual(result["max_fake_probability"], 80)
        self.assertEqual(len(result["frame_details"]), 5)
        sampled_paths = mock_classify.call_args.args[0]
        self.assertEqual(sampled_paths, ["frame_0.png", "frame_2.png", "frame_4.png", "frame_6.png", "frame_9.png"])

    def test_video_frame_ensemble_can_classify_every_supplied_frame(self):
        frame_paths = [
            "frame_{0}.png".format(index) for index in range(7)
        ]
        frame_results = [
            {"label": "REAL", "confidence": 80, "fake_probability": 20}
            for _ in frame_paths
        ]
        with patch(
            "ml_app.views.classify_images",
            return_value=frame_results,
        ) as mock_classify:
            result = analyze_video_frames(frame_paths, max_frames=len(frame_paths))

        self.assertEqual(mock_classify.call_args.args[0], frame_paths)
        self.assertEqual(result["sample_count"], len(frame_paths))
        self.assertEqual(
            [detail["image_name"] for detail in result["frame_details"]],
            frame_paths,
        )

    def test_general_video_analysis_flags_majority_synthetic_frame_signals(self):
        frame_results = [
            {
                "label": "INCONCLUSIVE",
                "synthetic_detected": detected,
                "synthetic_probability": 70.0,
            }
            for detected in (True, True, True, False, False)
        ]
        with patch(
            "ml_app.views.classify_general_image",
            side_effect=frame_results,
        ) as mock_classify:
            result = analyze_general_video_frames(
                ["frame_{0}.png".format(index) for index in range(10)]
            )

        self.assertEqual(result["prediction"], "LIKELY FAKE")
        self.assertEqual(result["sample_count"], 5)
        self.assertEqual(result["synthetic_frame_count"], 3)
        self.assertEqual(result["classified_fake_frame_count"], 0)
        self.assertEqual(
            mock_classify.call_args_list[0].args[0],
            "frame_0.png",
        )
        self.assertEqual(
            [call.args[0] for call in mock_classify.call_args_list],
            ["frame_0.png", "frame_2.png", "frame_4.png", "frame_6.png", "frame_9.png"],
        )

    def test_general_video_analysis_requires_repeated_temporal_evidence(self):
        frame_results = [
            {
                "label": "INCONCLUSIVE",
                "synthetic_detected": detected,
                "synthetic_probability": probability,
            }
            for detected, probability in (
                (True, 75.0),
                (False, 60.0),
                (True, 75.0),
                (False, 60.0),
                (False, 60.0),
            )
        ]
        with patch(
            "ml_app.views.classify_general_image",
            side_effect=frame_results,
        ):
            result = analyze_general_video_frames(
                ["frame_{0}.png".format(index) for index in range(5)]
            )

        self.assertEqual(result["prediction"], "LIKELY FAKE")
        self.assertEqual(result["synthetic_frame_count"], 2)
        self.assertAlmostEqual(result["synthetic_frame_ratio"], 0.4)

    def test_general_video_analysis_can_classify_every_supplied_frame(self):
        frame_paths = [
            "frame_{0}.png".format(index) for index in range(7)
        ]
        frame_results = [
            {
                "label": "REAL",
                "synthetic_detected": False,
                "synthetic_probability": 10.0,
            }
            for _ in frame_paths
        ]
        with patch(
            "ml_app.views.classify_general_image",
            side_effect=frame_results,
        ) as mock_classify:
            result = analyze_general_video_frames(
                frame_paths,
                max_frames=len(frame_paths),
            )

        self.assertEqual(mock_classify.call_count, len(frame_paths))
        self.assertEqual(result["sample_count"], len(frame_paths))
        self.assertEqual(
            [detail["image_name"] for detail in result["frame_details"]],
            frame_paths,
        )

    def test_frame_dashboard_combines_detector_labels_and_counts_frames(self):
        dashboard = build_frame_dashboard(
            [
                {"prediction": "FAKE", "face_prediction": "FAKE"},
                {"prediction": "REAL", "face_prediction": None},
                {"prediction": "FAKE", "face_prediction": "REAL"},
                {"prediction": "INCONCLUSIVE", "face_prediction": None},
            ]
        )

        self.assertEqual(
            [frame["dashboard_label"] for frame in dashboard["frames"]],
            ["FAKE", "REAL", "INCONCLUSIVE", "INCONCLUSIVE"],
        )
        self.assertEqual(dashboard["total_count"], 4)
        self.assertEqual(dashboard["fake_count"], 1)
        self.assertEqual(dashboard["real_count"], 1)
        self.assertEqual(dashboard["inconclusive_count"], 2)

    def test_frame_dashboard_template_renders_frame_cards_and_filters(self):
        dashboard = build_frame_dashboard(
            [
                {
                    "sample_number": 3,
                    "source_frame_number": 25,
                    "timestamp": "1.20s",
                    "image_name": "sample_frame.png",
                    "prediction": "FAKE",
                    "synthetic_probability": 82.5,
                    "face_present": True,
                    "face_prediction": "FAKE",
                    "face_fake_probability": 76.0,
                }
            ]
        )
        rendered = render_to_string(
            "predict.html",
            {
                "frame_dashboard": dashboard,
                "analysis_report": {
                    "summary": "",
                    "metrics": [],
                    "limitations": [],
                },
                "output": "FAKE",
                "confidence": 0,
                "video_confidence": 0,
            },
        )

        self.assertIn("Video frame dashboard", rendered)
        self.assertIn('data-frame-status="FAKE"', rendered)
        self.assertIn("Source frame 25", rendered)
        self.assertIn("data-frame-filter=\"REAL\"", rendered)

    def test_general_video_signal_overrides_legacy_real_consensus(self):
        positive_signal = {"prediction": "LIKELY FAKE"}
        self.assertEqual(
            combine_video_predictions("REAL", "REAL", positive_signal),
            "LIKELY FAKE",
        )
        self.assertEqual(
            combine_video_predictions(
                "REAL",
                "REAL",
                {"prediction": "INCONCLUSIVE"},
            ),
            "REAL",
        )
        self.assertEqual(
            combine_video_predictions("REAL", None, None),
            "REAL",
        )

    def test_ensemble_is_inconclusive_when_models_disagree(self):
        self.assertEqual(combine_model_predictions("REAL", "FAKE"), "INCONCLUSIVE")
        self.assertEqual(combine_model_predictions("FAKE", "FAKE"), "FAKE")

    def test_inconclusive_display_uses_fake_fallback(self):
        self.assertEqual(display_model_estimate("INCONCLUSIVE"), "FAKE")
        self.assertEqual(display_model_estimate("REAL"), "REAL")
        self.assertEqual(display_model_estimate("FAKE"), "FAKE")
        self.assertEqual(display_model_estimate("LIKELY FAKE"), "LIKELY FAKE")

    @patch("ml_app.views.image_model_available", return_value=False)
    @patch("ml_app.views.general_image_model_available", return_value=False)
    def test_image_upload_reports_missing_models(
        self,
        _mock_general_model_available,
        _mock_face_model_available,
    ):
        image_bytes = BytesIO()
        Image.new("RGB", (16, 16), color=(30, 60, 90)).save(image_bytes, format="PNG")
        image_bytes.seek(0)
        image = SimpleUploadedFile(
            "portrait.png",
            image_bytes.read(),
            content_type="image/png",
        )

        response = self.client.post(
            "/",
            {"upload_video_file": image, "sequence_length": 20},
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No image detector is installed")


class MissingModelViewTests(TestCase):
    @patch("ml_app.views.get_accurate_model", return_value=None)
    def test_upload_shows_error_when_no_model_is_available(self, _mock_model):
        video = SimpleUploadedFile(
            "sample.mp4",
            b"video",
            content_type="video/mp4",
        )

        response = self.client.post(
            "/",
            {"upload_video_file": video, "sequence_length": 10},
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No trained model for 10 frames was found.")
        self.assertNotIn("file_name", self.client.session)

    @patch("ml_app.views.get_accurate_model", return_value=None)
    def test_predict_shows_error_if_model_is_missing_after_upload(self, _mock_model):
        session = self.client.session
        session["file_name"] = "uploaded_videos/sample.mp4"
        session["sequence_length"] = 10
        session.save()

        response = self.client.get("/predict/")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No trained model for 10 frames was found.")
