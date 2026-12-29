from django.shortcuts import render, redirect
import torch
import torchvision
from torchvision import transforms, models
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import face_recognition
from torch.autograd import Variable
import time
import sys
from torch import nn
import json
import glob
import copy
import uuid
import logging
from functools import lru_cache
from torchvision import models
import shutil
from PIL import Image as pImage
from PIL import UnidentifiedImageError
import time
from django.conf import settings
from raiw_source_classify import SourceClassifier
from transformers import AutoImageProcessor, AutoModelForImageClassification
from .forms import VideoUploadForm

index_template_name = 'index.html'
predict_template_name = 'predict.html'
about_template_name = "about.html"
logger = logging.getLogger(__name__)

# This is the decision boundary for the model's two-class softmax output; it is
# not a calibrated probability or guarantee of authenticity.
FACE_FAKE_THRESHOLD_PERCENT = 50.0

im_size = 112
mean=[0.485, 0.456, 0.406]
std=[0.229, 0.224, 0.225]
sm = nn.Softmax(dim=1)
inv_normalize =  transforms.Normalize(mean=-1*np.divide(mean,std),std=np.divide([1,1,1],std))
if torch.cuda.is_available():
    device = 'gpu'
else:
    device = 'cpu'

train_transforms = transforms.Compose([
                                        transforms.ToPILImage(),
                                        transforms.Resize((im_size,im_size)),
                                        transforms.ToTensor(),
                                        transforms.Normalize(mean,std)])

class Model(nn.Module):

    def __init__(self, num_classes,latent_dim= 2048, lstm_layers=1 , hidden_dim = 2048, bidirectional = False):
        super(Model, self).__init__()
        model = models.resnext50_32x4d(weights=None)
        self.model = nn.Sequential(*list(model.children())[:-2])
        self.lstm = nn.LSTM(latent_dim,hidden_dim, lstm_layers,  bidirectional)
        self.relu = nn.LeakyReLU()
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(2048,num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        batch_size,seq_length, c, h, w = x.shape
        x = x.view(batch_size * seq_length, c, h, w)
        fmap = self.model(x)
        x = self.avgpool(fmap)
        x = x.view(batch_size,seq_length,2048)
        x_lstm,_ = self.lstm(x,None)
        return fmap,self.dp(self.linear1(x_lstm[:,-1,:]))


def sample_video_frames(video_path, sample_count):
    if sample_count <= 0:
        raise ValueError("The number of video frames to sample must be positive.")

    capture = cv2.VideoCapture(video_path)
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            raise ValueError("Unable to read frames from the uploaded video.")

        frame_indices = np.linspace(0, frame_count - 1, sample_count, dtype=int)
        frames = []
        target_index = 0
        frame_index = 0
        last_frame = None
        while target_index < len(frame_indices):
            success, frame = capture.read()
            if not success:
                break
            last_frame = frame
            while (
                target_index < len(frame_indices)
                and frame_index == frame_indices[target_index]
            ):
                frames.append(frame.copy())
                target_index += 1
            frame_index += 1

        if last_frame is None:
            raise ValueError("Unable to read frames from the uploaded video.")
        while target_index < len(frame_indices):
            frames.append(last_frame.copy())
            target_index += 1
        return frames
    finally:
        capture.release()


def get_video_metadata(video_path):
    capture = cv2.VideoCapture(video_path)
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()

    return {
        "frame_count": frame_count if frame_count > 0 else None,
        "fps": fps if fps > 0 else None,
        "duration_seconds": frame_count / fps if frame_count > 0 and fps > 0 else None,
        "width": width if width > 0 else None,
        "height": height if height > 0 else None,
    }


class validation_dataset(Dataset):
    def __init__(self,video_names,sequence_length=60,transform = None,sampled_frames=None):
        self.video_names = video_names
        self.transform = transform
        self.count = sequence_length
        self.sampled_frames = sampled_frames

    def __len__(self):
        return len(self.video_names)

    def __getitem__(self,idx):
        frames = (
            self.sampled_frames[idx]
            if self.sampled_frames is not None
            else sample_video_frames(self.video_names[idx], self.count)
        )
        transformed_frames = []
        for frame in frames:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            if face_locations:
                top, right, bottom, left = face_locations[0]
                frame = frame[top:bottom, left:right, :]
            transformed_frames.append(self.transform(frame))

        return torch.stack(transformed_frames).unsqueeze(0)

def im_convert(tensor, video_file_name):
    """ Display a tensor as an image. """
    image = tensor.to("cpu").clone().detach()
    image = image.squeeze()
    image = inv_normalize(image)
    image = image.numpy()
    image = image.transpose(1,2,0)
    image = image.clip(0, 1)
    # This image is not used
    # cv2.imwrite(os.path.join(settings.PROJECT_DIR, 'uploaded_images', video_file_name+'_convert_2.png'),image*255)
    return image

def im_plot(tensor):
    image = tensor.cpu().numpy().transpose(1,2,0)
    b,g,r = cv2.split(image)
    image = cv2.merge((r,g,b))
    image = image*[0.22803, 0.22145, 0.216989] +  [0.43216, 0.394666, 0.37645]
    image = image*255.0
    plt.imshow(image.astype('uint8'))
    plt.show()


def predict(model,img,path = './', video_file_name=""):
  fmap,logits = model(img.to(device))
  img = im_convert(img[:,-1,:,:,:], video_file_name)
  params = list(model.parameters())
  weight_softmax = model.linear1.weight.detach().cpu().numpy()
  logits = sm(logits)
  _,prediction = torch.max(logits,1)
  confidence = logits[:,int(prediction.item())].item()*100
  print('confidence of prediction:',logits[:,int(prediction.item())].item()*100)  
  return [int(prediction.item()),confidence]

def plot_heat_map(i, model, img, path = './', video_file_name=''):
  fmap,logits = model(img.to(device))
  params = list(model.parameters())
  weight_softmax = model.linear1.weight.detach().cpu().numpy()
  logits = sm(logits)
  _,prediction = torch.max(logits,1)
  idx = np.argmax(logits.detach().cpu().numpy())
  bz, nc, h, w = fmap.shape
  #out = np.dot(fmap[-1].detach().cpu().numpy().reshape((nc, h*w)).T,weight_softmax[idx,:].T)
  out = np.dot(fmap[i].detach().cpu().numpy().reshape((nc, h*w)).T,weight_softmax[idx,:].T)
  predict = out.reshape(h,w)
  predict = predict - np.min(predict)
  predict_img = predict / np.max(predict)
  predict_img = np.uint8(255*predict_img)
  out = cv2.resize(predict_img, (im_size,im_size))
  heatmap = cv2.applyColorMap(out, cv2.COLORMAP_JET)
  img = im_convert(img[:,-1,:,:,:], video_file_name)
  result = heatmap * 0.5 + img*0.8*255
  # Saving heatmap - Start
  heatmap_name = video_file_name+"_heatmap_"+str(i)+".png"
  image_name = os.path.join(settings.PROJECT_DIR, 'uploaded_images', heatmap_name)
  cv2.imwrite(image_name,result)
  # Saving heatmap - End
  result1 = heatmap * 0.5/255 + img*0.8
  r,g,b = cv2.split(result1)
  result1 = cv2.merge((r,g,b))
  return image_name

# Model Selection
def get_accurate_model(sequence_length):
    list_models = glob.glob(os.path.join(settings.PROJECT_DIR, "models", "*.pt"))
    sequence_models = []

    for model_path in list_models:
        model_filename = os.path.basename(model_path)
        try:
            parts = model_filename.split("_")
            accuracy = float(parts[1])
            model_sequence_length = int(parts[3])
        except (IndexError, ValueError):
            continue

        if model_sequence_length == sequence_length:
            sequence_models.append((accuracy, model_path))

    if not sequence_models:
        return None

    return max(sequence_models, key=lambda model: model[0])[1]


def image_model_directory():
    configured_directory = os.environ.get("DEEPFAKE_IMAGE_MODEL_DIR")
    return configured_directory or os.path.join(
        settings.PROJECT_DIR,
        "models",
        "image_detector",
    )


def general_image_model_path():
    return os.path.join(
        settings.PROJECT_DIR,
        "models",
        "general_image_detector",
        "multi-provider-source-v12.npz",
    )


def general_image_model_available():
    return os.path.isfile(general_image_model_path())


def image_model_available():
    model_directory = image_model_directory()
    required_files = ("config.json", "preprocessor_config.json", "model.safetensors")
    return all(
        os.path.isfile(os.path.join(model_directory, filename))
        for filename in required_files
    )


@lru_cache(maxsize=1)
def load_general_image_detector(model_path):
    return SourceClassifier(weights_path=model_path)


@lru_cache(maxsize=1)
def load_image_detector(model_directory):
    processor = AutoImageProcessor.from_pretrained(
        model_directory,
        local_files_only=True,
    )
    model = AutoModelForImageClassification.from_pretrained(
        model_directory,
        local_files_only=True,
        use_safetensors=True,
    )
    model.to(torch.device("cpu"))
    model.eval()
    return processor, model


def classify_general_image(image_path):
    detector = load_general_image_detector(general_image_model_path())
    result = detector.classify(image_path)
    if result.reason != "classified":
        label = "INCONCLUSIVE"
    else:
        label = "FAKE" if result.synthetic_detected else "REAL"

    return {
        "label": label,
        "synthetic_detected": result.synthetic_detected,
        "synthetic_probability": float(result.synthetic_probability * 100),
        "reason": result.reason,
        "source_family": None if result.label == "unknown" else result.label,
        "source_version": result.version_subfamily,
        "model_revision": result.model_revision,
    }


def classify_image_batch(images):
    if not images:
        raise ValueError("At least one image is required for classification.")
    processor, model = load_image_detector(image_model_directory())
    model_inputs = processor(images=images, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**model_inputs).logits
        probabilities = torch.softmax(logits, dim=-1)

    label_by_id = {
        int(label_id): label.strip().lower()
        for label_id, label in model.config.id2label.items()
    }
    fake_label_ids = [
        label_id for label_id, label in label_by_id.items() if label == "fake"
    ]
    if len(fake_label_ids) != 1:
        raise ValueError("Image model must define exactly one Fake class.")

    fake_label_id = fake_label_ids[0]
    classifications = []
    for image_probabilities in probabilities:
        fake_probability = float(image_probabilities[fake_label_id].item() * 100)
        if fake_probability >= FACE_FAKE_THRESHOLD_PERCENT:
            label = "FAKE"
            confidence = fake_probability
        else:
            label = "REAL"
            real_label_ids = [
                label_id
                for label_id, configured_label in label_by_id.items()
                if configured_label == "real"
            ]
            if len(real_label_ids) != 1:
                raise ValueError("Image model must define exactly one Real class.")
            real_probability = float(
                image_probabilities[real_label_ids[0]].item() * 100
            )
            confidence = real_probability
        classifications.append(
            {
                "label": label,
                "confidence": confidence,
                "fake_probability": fake_probability,
            }
        )

    return classifications


def classify_images(image_paths):
    if not image_paths:
        raise ValueError("At least one image is required for classification.")

    images = []
    try:
        for image_path in image_paths:
            with pImage.open(image_path) as source_image:
                images.append(source_image.convert("RGB"))
        return classify_image_batch(images)
    finally:
        for image in images:
            image.close()


def classify_image(image_path):
    with pImage.open(image_path) as source_image:
        image = source_image.convert("RGB")
    try:
        image_size = image.size
        face_locations = face_recognition.face_locations(np.asarray(image))
        if not face_locations:
            return {
                "label": "INCONCLUSIVE",
                "confidence": 0.0,
                "fake_probability": None,
                "face_count": 0,
                "image_width": image_size[0],
                "image_height": image_size[1],
                "warning": (
                    "No human face was detected. The face-image classifier cannot assess "
                    "this image; use the full-image AI-source result when available."
                ),
            }

        face_images = []
        try:
            for top, right, bottom, left in face_locations:
                padding = int(max(right - left, bottom - top) * 0.2)
                face_images.append(
                    image.crop(
                        (
                            max(0, left - padding),
                            max(0, top - padding),
                            min(image.width, right + padding),
                            min(image.height, bottom + padding),
                        )
                    )
                )
            face_predictions = classify_image_batch(face_images)
        finally:
            for face_image in face_images:
                face_image.close()

        fake_probability = sum(
            prediction["fake_probability"] for prediction in face_predictions
        ) / len(face_predictions)
        label = (
            "FAKE"
            if fake_probability >= FACE_FAKE_THRESHOLD_PERCENT
            else "REAL"
        )
        return {
            "label": label,
            "confidence": (
                fake_probability if label == "FAKE" else 100 - fake_probability
            ),
            "fake_probability": fake_probability,
            "face_count": len(face_locations),
            "image_width": image_size[0],
            "image_height": image_size[1],
        }
    finally:
        image.close()


def analyze_video_frames(frame_paths, max_frames=5):
    if not frame_paths:
        raise ValueError("No face frames are available for image-model analysis.")
    if max_frames <= 0:
        raise ValueError("The maximum number of analyzed frames must be positive.")

    sample_count = min(len(frame_paths), max_frames)
    sample_indices = np.linspace(0, len(frame_paths) - 1, sample_count, dtype=int)
    sampled_paths = [frame_paths[index] for index in sample_indices]
    frame_results = classify_images(sampled_paths)
    fake_probabilities = [result["fake_probability"] for result in frame_results]
    average_fake_probability = sum(fake_probabilities) / len(frame_results)

    if average_fake_probability >= FACE_FAKE_THRESHOLD_PERCENT:
        prediction = "FAKE"
    elif average_fake_probability < FACE_FAKE_THRESHOLD_PERCENT:
        prediction = "REAL"
    else:
        prediction = "INCONCLUSIVE"

    return {
        "prediction": prediction,
        "fake_probability": average_fake_probability,
        "sample_count": len(sampled_paths),
        "fake_frame_count": sum(result["label"] == "FAKE" for result in frame_results),
        "real_frame_count": sum(result["label"] == "REAL" for result in frame_results),
        "min_fake_probability": min(fake_probabilities),
        "max_fake_probability": max(fake_probabilities),
        "frame_details": [
            {
                "sample_number": index + 1,
                "image_name": os.path.basename(sampled_paths[index]),
                "prediction": result["label"],
                "fake_probability": result["fake_probability"],
                "confidence": result["confidence"],
            }
            for index, result in enumerate(frame_results)
        ],
    }


def analyze_general_video_frames(frame_paths, max_frames=5):
    if not frame_paths:
        raise ValueError("No video frames are available for AI-image analysis.")
    if max_frames <= 0:
        raise ValueError("The maximum number of analyzed frames must be positive.")

    sample_count = min(len(frame_paths), max_frames)
    sample_indices = np.linspace(0, len(frame_paths) - 1, sample_count, dtype=int)
    sampled_paths = [frame_paths[index] for index in sample_indices]
    frame_results = [classify_general_image(path) for path in sampled_paths]
    synthetic_frame_count = sum(
        result["synthetic_detected"] for result in frame_results
    )
    average_synthetic_probability = sum(
        result["synthetic_probability"] for result in frame_results
    ) / len(frame_results)
    synthetic_frame_ratio = synthetic_frame_count / len(frame_results)

    # A single frame can be a compression or generation artifact. Require
    # repeated temporal evidence, while remaining sensitive to short AI clips.
    likely_fake = (
        synthetic_frame_ratio >= 0.6
        or (
            synthetic_frame_ratio >= 0.4
            and average_synthetic_probability >= 60.0
        )
    )
    prediction = "LIKELY FAKE" if likely_fake else "INCONCLUSIVE"

    return {
        "prediction": prediction,
        "sample_count": len(sampled_paths),
        "synthetic_frame_count": synthetic_frame_count,
        "synthetic_frame_ratio": synthetic_frame_ratio,
        "classified_fake_frame_count": sum(
            result["label"] == "FAKE" for result in frame_results
        ),
        "average_synthetic_probability": average_synthetic_probability,
        "frame_details": [
            {
                "sample_number": index + 1,
                "image_name": os.path.basename(sampled_paths[index]),
                "prediction": result["label"],
                "synthetic_detected": bool(result["synthetic_detected"]),
                "synthetic_probability": float(
                    result["synthetic_probability"]
                ),
            }
            for index, result in enumerate(frame_results)
        ],
    }


def build_frame_dashboard(frame_details):
    dashboard_frames = []
    for frame in frame_details:
        ai_label = frame["prediction"]
        face_label = frame["face_prediction"]
        confident_labels = [
            label for label in (ai_label, face_label)
            if label in ("FAKE", "REAL")
        ]
        if len(confident_labels) == 2:
            dashboard_label = (
                confident_labels[0]
                if confident_labels[0] == confident_labels[1]
                else "INCONCLUSIVE"
            )
        elif confident_labels:
            dashboard_label = confident_labels[0]
        else:
            dashboard_label = "INCONCLUSIVE"

        dashboard_frame = dict(frame)
        dashboard_frame["dashboard_label"] = dashboard_label
        dashboard_frames.append(dashboard_frame)

    return {
        "frames": dashboard_frames,
        "total_count": len(dashboard_frames),
        "fake_count": sum(
            frame["dashboard_label"] == "FAKE" for frame in dashboard_frames
        ),
        "real_count": sum(
            frame["dashboard_label"] == "REAL" for frame in dashboard_frames
        ),
        "inconclusive_count": sum(
            frame["dashboard_label"] == "INCONCLUSIVE"
            for frame in dashboard_frames
        ),
    }


def combine_model_predictions(video_prediction, frame_prediction):
    if video_prediction == frame_prediction:
        return video_prediction
    return "INCONCLUSIVE"


def combine_video_predictions(video_prediction, frame_prediction, general_frame_analysis):
    if (
        general_frame_analysis
        and general_frame_analysis["prediction"] == "LIKELY FAKE"
    ):
        return "LIKELY FAKE"
    if frame_prediction is None:
        return video_prediction
    return combine_model_predictions(video_prediction, frame_prediction)


def display_model_estimate(prediction):
    return "FAKE" if prediction == "INCONCLUSIVE" else prediction


def combine_image_predictions(general_result, face_result):
    general_label = general_result["label"] if general_result else "INCONCLUSIVE"
    face_label = face_result["label"] if face_result else "INCONCLUSIVE"
    usable_labels = [
        label
        for label in (general_label, face_label)
        if label in {"REAL", "FAKE"}
    ]

    if general_label == "FAKE" and face_label == "REAL":
        return (
            "LIKELY FAKE",
            "The general AI-image detector flagged synthetic content, while the face-only detector said REAL. The face result does not rule out AI generation; treat this as a likely synthetic image, not proof.",
        )
    if (
        face_label == "FAKE"
        and general_label != "FAKE"
        and general_result
        and general_result.get("synthetic_detected", False)
    ):
        return (
            "LIKELY FAKE",
            "The general detector found a synthetic signal but abstained, and the face-image detector flagged the image. Treat this as likely synthetic, not proof.",
        )
    if (
        face_label == "FAKE"
        and general_result
        and general_label == "INCONCLUSIVE"
        and not general_result.get("synthetic_detected", False)
    ):
        return (
            "REAL",
            "The face-only detector flagged this image, but the general AI-image detector found no synthetic signal and abstained on source attribution. The best estimate is REAL, but this is not proof.",
        )
    if face_label == "FAKE" and general_label == "INCONCLUSIVE":
        return (
            "INCONCLUSIVE",
            "Only the older face-image detector flagged this image. The general detector did not confirm synthetic content, so the face-only result is not enough to call it fake.",
        )
    if general_result and general_label == "INCONCLUSIVE" and face_label == "REAL":
        return (
            "REAL",
            "The face-image detector estimates REAL. The general AI-image detector abstained, so its signal does not override the face result. Treat this estimate as tentative, not proof.",
        )
    if len(usable_labels) == 2:
        if usable_labels[0] == usable_labels[1]:
            return (
                usable_labels[0],
                "Both image detectors agree. Their estimates are not proof of authenticity.",
            )
        return (
            "INCONCLUSIVE",
            "The general-image and face-image detectors disagree, so the overall estimate is inconclusive.",
        )
    if usable_labels:
        return (
            usable_labels[0],
            "Only one detector returned a usable estimate; treat it as tentative, not proof.",
        )
    return (
        "INCONCLUSIVE",
        "Neither detector returned a usable real/fake estimate for this image.",
    )


ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'gif', 'webm', 'avi', '3gp', 'wmv', 'flv', 'mkv'}
ALLOWED_IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png', 'webp', 'bmp'}


def uploaded_media_type(filename):
    extension = os.path.splitext(filename)[1].lower().lstrip('.')
    if extension in ALLOWED_VIDEO_EXTENSIONS:
        return "video"
    if extension in ALLOWED_IMAGE_EXTENSIONS:
        return "image"
    return None


def index(request):
    if request.method == 'GET':
        video_upload_form = VideoUploadForm()
        if 'file_name' in request.session:
            del request.session['file_name']
        if 'preprocessed_images' in request.session:
            del request.session['preprocessed_images']
        if 'faces_cropped_images' in request.session:
            del request.session['faces_cropped_images']
        if 'image_file_name' in request.session:
            del request.session['image_file_name']
        return render(request, index_template_name, {"form": video_upload_form})
    else:
        video_upload_form = VideoUploadForm(request.POST, request.FILES)
        if video_upload_form.is_valid():
            video_file = video_upload_form.cleaned_data['upload_video_file']
            video_file_ext = video_file.name.split('.')[-1]
            media_type = uploaded_media_type(video_file.name)
            if media_type is None:
                video_upload_form.add_error(
                    "upload_video_file",
                    "Only supported video and image files are allowed.",
                )
                return render(request, index_template_name, {"form": video_upload_form})

            if video_file.size > int(settings.MAX_UPLOAD_SIZE):
                video_upload_form.add_error("upload_video_file", "Maximum file size 1024 MB")
                return render(request, index_template_name, {"form": video_upload_form})

            if media_type == "image":
                try:
                    with pImage.open(video_file) as image:
                        image.verify()
                except (UnidentifiedImageError, OSError):
                    video_upload_form.add_error(
                        "upload_video_file",
                        "The selected file is not a valid image.",
                    )
                    return render(request, index_template_name, {"form": video_upload_form})

                general_model_is_available = general_image_model_available()
                face_model_is_available = image_model_available()
                if not general_model_is_available and not face_model_is_available:
                    video_upload_form.add_error(
                        "upload_video_file",
                        "No image detector is installed. Add the general-image model or the dedicated face-image model.",
                    )
                    return render(request, index_template_name, {"form": video_upload_form})

                video_file.seek(0)
                saved_image_file = f"uploaded_image_{uuid.uuid4().hex}.{video_file_ext.lower()}"
                image_path = os.path.join(
                    settings.PROJECT_DIR,
                    'uploaded_images',
                    saved_image_file,
                )
                with open(image_path, 'wb') as image_destination:
                    shutil.copyfileobj(video_file, image_destination)
                request.session.pop('file_name', None)
                request.session['image_file_name'] = saved_image_file
                return redirect('ml_app:predict')

            sequence_length = video_upload_form.cleaned_data['sequence_length']

            if sequence_length is None or sequence_length <= 0:
                video_upload_form.add_error("sequence_length", "Sequence Length must be greater than 0")
                return render(request, index_template_name, {"form": video_upload_form})

            if get_accurate_model(sequence_length) is None:
                video_upload_form.add_error(
                    "sequence_length",
                    f"No trained model for {sequence_length} frames was found. "
                    "Add a matching .pt checkpoint to the models folder.",
                )
                return render(request, index_template_name, {"form": video_upload_form})
            
            saved_video_file = 'uploaded_file_'+str(int(time.time()))+"."+video_file_ext
            if settings.DEBUG:
                with open(os.path.join(settings.PROJECT_DIR, 'uploaded_videos', saved_video_file), 'wb') as vFile:
                    shutil.copyfileobj(video_file, vFile)
                request.session['file_name'] = os.path.join(settings.PROJECT_DIR, 'uploaded_videos', saved_video_file)
            else:
                with open(os.path.join(settings.PROJECT_DIR, 'uploaded_videos','app','uploaded_videos', saved_video_file), 'wb') as vFile:
                    shutil.copyfileobj(video_file, vFile)
                request.session['file_name'] = os.path.join(settings.PROJECT_DIR, 'uploaded_videos','app','uploaded_videos', saved_video_file)
            request.session['sequence_length'] = sequence_length
            request.session.pop('image_file_name', None)
            return redirect('ml_app:predict')
        else:
            return render(request, index_template_name, {"form": video_upload_form})

def predict_page(request):
    if request.method == "GET":
        if 'image_file_name' in request.session:
            image_file_name = request.session['image_file_name']
            general_model_is_available = general_image_model_available()
            face_model_is_available = image_model_available()
            if not general_model_is_available and not face_model_is_available:
                return render(
                    request,
                    index_template_name,
                    {
                        "form": VideoUploadForm(),
                        "model_error": (
                            "No image detector is installed. Add the general-image model "
                            "or the dedicated face-image model."
                        ),
                    },
                )

            image_path = os.path.join(
                settings.PROJECT_DIR,
                'uploaded_images',
                image_file_name,
            )
            with pImage.open(image_path) as source_image:
                image_width, image_height = source_image.size

            general_result = None
            general_error = ""
            if general_model_is_available:
                try:
                    general_result = classify_general_image(image_path)
                except (OSError, RuntimeError, ValueError) as error:
                    logger.exception("General image detector failed for %s", image_file_name)
                    general_error = str(error)

            face_result = None
            face_error = ""
            if face_model_is_available:
                try:
                    face_result = classify_image(image_path)
                except (OSError, RuntimeError, ValueError) as error:
                    logger.exception("Face image detector failed for %s", image_file_name)
                    face_error = str(error)

            detector_consensus, summary = combine_image_predictions(
                general_result,
                face_result,
            )
            output = detector_consensus
            uncertain_fallback = detector_consensus == "INCONCLUSIVE"

            image_report_metrics = [
                {"label": "Input file", "value": image_file_name},
                {
                    "label": "Image dimensions",
                    "value": "{0} x {1} pixels".format(image_width, image_height),
                },
                {
                    "label": "Detected human faces",
                    "value": str(face_result["face_count"] if face_result else "Not analyzed"),
                },
                {"label": "Overall model estimate", "value": output},
                {
                    "label": "Detector consensus",
                    "value": detector_consensus,
                },
            ]
            if general_result:
                image_report_metrics.extend(
                    [
                        {
                            "label": "General AI-image detector",
                            "value": "RAIW source classifier ({0})".format(
                                general_result["model_revision"]
                            ),
                        },
                        {
                            "label": "Synthetic-image signal",
                            "value": (
                                "Abstained"
                                if general_result["reason"] != "classified"
                                else (
                                    "Detected"
                                    if general_result["synthetic_detected"]
                                    else "Not detected"
                                )
                            ),
                        },
                        {
                            "label": "Synthetic probability",
                            "value": (
                                "Not available"
                                if general_result["reason"] == "feature_unavailable"
                                else "{0:.1f}%{1}".format(
                                    general_result["synthetic_probability"],
                                    " (abstained; not a real/fake decision)"
                                    if general_result["reason"] != "classified"
                                    else "",
                                )
                            ),
                        },
                        {
                            "label": "Likely generator family (unverified)",
                            "value": general_result["source_family"] or "Not attributed",
                        },
                    ]
                )
                if general_result["source_version"]:
                    image_report_metrics.append(
                        {
                            "label": "Generator pipeline hint (unverified)",
                            "value": general_result["source_version"],
                        }
                    )
                image_report_metrics.append(
                    {
                        "label": "General detector status",
                        "value": general_result["reason"].replace("_", " ").capitalize(),
                    }
                )
            else:
                image_report_metrics.append(
                    {
                        "label": "General AI-image detector",
                        "value": (
                            "Unavailable: {0}".format(general_error)
                            if general_error
                            else "Not installed"
                        ),
                    }
                )

            if face_result and face_result["fake_probability"] is not None:
                image_report_metrics.extend(
                    [
                        {
                            "label": "Face-image detector estimate",
                            "value": face_result["label"],
                        },
                        {
                            "label": "Face-image fake probability",
                            "value": "{0:.1f}%".format(face_result["fake_probability"]),
                        },
                    ]
                )
            else:
                image_report_metrics.append(
                    {
                        "label": "Face-image detector",
                        "value": (
                            "Unavailable: {0}".format(face_error)
                            if face_error
                            else (
                                "No human face detected"
                                if face_result
                                else "Not installed"
                            )
                        ),
                    }
                )

            image_report = {
                "summary": summary,
                "metrics": image_report_metrics,
                "limitations": [
                    "The general detector targets AI-generated images; it does not prove whether an image was manipulated or swapped.",
                    "The general detector's benchmark claims are publisher-reported and have not been independently validated here.",
                    "The face-image detector analyzes human faces only; animal faces are not localized or validated.",
                    "The general AI-source detector analyzes the full image, including animal-containing images, but animal-specific accuracy has not been validated.",
                    "Model scores are estimates, may be wrong on unfamiliar inputs, and are not forensic proof.",
                ],
            }
            image_warning_parts = []
            if uncertain_fallback:
                image_warning_parts.append(
                    "The image detectors were inconclusive. The image result remains INCONCLUSIVE rather than being forced to FAKE."
                )
            if general_result:
                image_warning_parts.append(
                    "The full-image AI-source detector analyzes the complete image, but its animal-specific accuracy is unverified."
                )
                if general_result["reason"] != "classified":
                    image_warning_parts.append(
                        "The full-image AI-source detector did not return a real/fake label; see its score and status in the report."
                    )
            elif general_error:
                image_warning_parts.append(
                    "The general-image detector failed; see the report for details."
                )
            else:
                image_warning_parts.append("The general-image detector is not installed.")
            if face_result and face_result["face_count"] == 0:
                image_warning_parts.append(
                    "No human face was detected, so the face-image detector could not assess this image."
                )
            elif face_result:
                image_warning_parts.append(
                    "The older ViT detector analyzes detected human faces only; animal faces are not localized."
                )
            elif face_error:
                image_warning_parts.append(
                    "The face-image detector failed; see the report for details."
                )
            elif face_model_is_available:
                image_warning_parts.append("The face-image detector did not return a result.")
            else:
                image_warning_parts.append("The face-image detector is not installed.")
            image_warning_parts.append(
                "Model outputs are estimates, may be wrong, and are not proof."
            )

            return render(
                request,
                predict_template_name,
                {
                    "image_prediction": True,
                    "image_warning": " ".join(image_warning_parts),
                    "original_image": image_file_name,
                    "output": output,
                    "uncertain_fallback": uncertain_fallback,
                    "confidence": round(
                        face_result.get("confidence", 0.0), 1
                    ) if face_result and not uncertain_fallback and output == face_result["label"] else 0.0,
                    "analysis_report": image_report,
                },
            )

        # Redirect to 'home' if 'file_name' is not in session
        if 'file_name' not in request.session:
            return redirect("ml_app:home")
        if 'file_name' in request.session:
            video_file = request.session['file_name']
        if 'sequence_length' in request.session:
            sequence_length = request.session['sequence_length']
        path_to_model = get_accurate_model(sequence_length)
        if path_to_model is None:
            return render(
                request,
                index_template_name,
                {
                    "form": VideoUploadForm(),
                    "model_error": (
                        f"No trained model for {sequence_length} frames was found. "
                        "Add a matching .pt checkpoint to the models folder."
                    ),
                },
            )

        path_to_videos = [video_file]
        video_file_name = os.path.basename(video_file)
        video_file_name_only = os.path.splitext(video_file_name)[0]
        # Production environment adjustments
        if not settings.DEBUG:
            production_video_name = os.path.join('/home/app/staticfiles/', video_file_name.split('/')[3])
            print("Production file name", production_video_name)
        else:
            production_video_name = video_file_name

        # Load model
        if(device == "gpu"):
            model = Model(2).cuda()  # Adjust the model instantiation according to your model structure
        else:
            model = Model(2).cpu()  # Adjust the model instantiation according to your model structure
        model.load_state_dict(
            torch.load(path_to_model, map_location=torch.device('cpu'), weights_only=True)
        )
        model.eval()
        start_time = time.time()
        # Display preprocessing images
        print("<=== | Started Videos Splitting | ===>")
        preprocessed_images = []
        faces_cropped_images = []
        frames = sample_video_frames(video_file, sequence_length)
        video_metadata = get_video_metadata(video_file)
        sampled_source_indices = (
            np.linspace(
                0,
                video_metadata["frame_count"] - 1,
                len(frames),
                dtype=int,
            )
            if video_metadata["frame_count"]
            else None
        )
        video_dataset = validation_dataset(
            path_to_videos,
            sequence_length=sequence_length,
            transform=train_transforms,
            sampled_frames=[frames],
        )

        print(f"Number of frames: {len(frames)}")
        # Process each frame for preprocessing and face cropping
        padding = 40
        faces_found = 0
        video_frame_details = []
        face_image_sample_numbers = {}
        for i in range(sequence_length):
            if i >= len(frames):
                break
            frame = frames[i]

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Save preprocessed image
            image_name = f"{video_file_name_only}_preprocessed_{i+1}.png"
            image_path = os.path.join(settings.PROJECT_DIR, 'uploaded_images', image_name)
            img_rgb = pImage.fromarray(rgb_frame, 'RGB')
            img_rgb.save(image_path)
            preprocessed_images.append(image_name)
            source_frame_index = (
                int(sampled_source_indices[i])
                if sampled_source_indices is not None
                else None
            )
            timestamp_seconds = (
                source_frame_index / video_metadata["fps"]
                if source_frame_index is not None and video_metadata["fps"]
                else None
            )
            video_frame_details.append(
                {
                    "sample_number": i + 1,
                    "source_frame_number": (
                        source_frame_index + 1
                        if source_frame_index is not None
                        else None
                    ),
                    "timestamp": (
                        "{0:.2f}s".format(timestamp_seconds)
                        if timestamp_seconds is not None
                        else "Unavailable"
                    ),
                    "image_name": image_name,
                    "prediction": "Not analyzed",
                    "synthetic_probability": None,
                    "face_present": False,
                    "face_prediction": None,
                    "face_fake_probability": None,
                }
            )

            # Face detection and cropping
            face_locations = face_recognition.face_locations(rgb_frame)
            if len(face_locations) == 0:
                continue

            top, right, bottom, left = face_locations[0]
            frame_height, frame_width = frame.shape[:2]
            frame_face = frame[
                max(0, top - padding):min(frame_height, bottom + padding),
                max(0, left - padding):min(frame_width, right + padding),
            ]

            # Convert cropped face image to RGB and save
            rgb_face = cv2.cvtColor(frame_face, cv2.COLOR_BGR2RGB)
            img_face_rgb = pImage.fromarray(rgb_face, 'RGB')
            image_name = f"{video_file_name_only}_cropped_faces_{i+1}.png"
            image_path = os.path.join(settings.PROJECT_DIR, 'uploaded_images', image_name)
            img_face_rgb.save(image_path)
            faces_found += 1
            faces_cropped_images.append(image_name)
            video_frame_details[-1]["face_present"] = True
            face_image_sample_numbers[image_name] = i + 1

        print("<=== | Videos Splitting and Face Cropping Done | ===>")
        print("--- %s seconds ---" % (time.time() - start_time))

        # Perform prediction
        try:
            heatmap_images = []
            output = ""
            confidence = 0.0

            for i in range(len(path_to_videos)):
                print("<=== | Started Prediction | ===>")
                prediction = predict(model, video_dataset[i], './', video_file_name_only)
                confidence = round(prediction[1], 1)
                output = "REAL" if prediction[0] == 1 else "FAKE"
                print("Prediction:", prediction[0], "==", output, "Confidence:", confidence)
                print("<=== | Prediction Done | ===>")
                print("--- %s seconds ---" % (time.time() - start_time))

                # Uncomment if you want to create heat map images
                # for j in range(sequence_length):
                #     heatmap_images.append(plot_heat_map(j, model, video_dataset[i], './', video_file_name_only))

            frame_analysis = None
            frame_analysis_error = ""
            if image_model_available():
                frame_image_paths = [
                    os.path.join(settings.PROJECT_DIR, "uploaded_images", image_name)
                    for image_name in faces_cropped_images
                ]
                try:
                    frame_analysis = analyze_video_frames(
                        frame_image_paths,
                        max_frames=len(frame_image_paths),
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    frame_analysis_error = str(error)
            else:
                frame_analysis_error = "The image-frame detector is not installed."

            general_video_analysis = None
            general_video_analysis_error = ""
            if general_image_model_available():
                frame_image_paths = [
                    os.path.join(settings.PROJECT_DIR, "uploaded_images", image_name)
                    for image_name in preprocessed_images
                ]
                try:
                    general_video_analysis = analyze_general_video_frames(
                        frame_image_paths,
                        max_frames=len(frame_image_paths),
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    general_video_analysis_error = str(error)
                    logger.exception(
                        "General video-frame detector failed for %s",
                        video_file_name,
                    )
            else:
                general_video_analysis_error = (
                    "The general AI-image detector is not installed."
                )

            if general_video_analysis:
                for detail in general_video_analysis["frame_details"]:
                    frame_detail = video_frame_details[
                        detail["sample_number"] - 1
                    ]
                    frame_detail["prediction"] = detail["prediction"]
                    frame_detail["synthetic_probability"] = detail[
                        "synthetic_probability"
                    ]

            if frame_analysis:
                for detail in frame_analysis["frame_details"]:
                    sample_number = face_image_sample_numbers[
                        detail["image_name"]
                    ]
                    frame_detail = video_frame_details[sample_number - 1]
                    frame_detail["face_prediction"] = detail["prediction"]
                    frame_detail["face_fake_probability"] = detail[
                        "fake_probability"
                    ]

            legacy_video_output = "INCONCLUSIVE" if faces_found == 0 else output
            detector_consensus = combine_video_predictions(
                legacy_video_output,
                frame_analysis["prediction"] if frame_analysis else None,
                general_video_analysis,
            )
            ensemble_output = display_model_estimate(detector_consensus)
            uncertain_fallback = detector_consensus == "INCONCLUSIVE"

            duration = video_metadata["duration_seconds"]
            resolution = (
                "{0} x {1} pixels".format(
                    video_metadata["width"],
                    video_metadata["height"],
                )
                if video_metadata["width"] and video_metadata["height"]
                else "Unavailable"
            )
            video_report_metrics = [
                {"label": "Input file", "value": video_file_name},
                {"label": "Overall model estimate", "value": ensemble_output},
                {
                    "label": "Detector consensus",
                    "value": detector_consensus,
                },
                {
                    "label": "Duration",
                    "value": "{0:.2f} seconds".format(duration) if duration else "Unavailable",
                },
                {"label": "Resolution", "value": resolution},
                {
                    "label": "Source frame count",
                    "value": str(video_metadata["frame_count"] or "Unavailable"),
                },
                {
                    "label": "Video-model sampling",
                    "value": "{0} frames sampled across the clip".format(len(frames)),
                },
                {
                    "label":                     "Sampled frames with a detected human face",
                    "value": "{0} of {1}".format(faces_found, len(frames)),
                },
                {
                    "label": "Video detector",
                    "value": "ResNeXt50 + LSTM ({0})".format(os.path.basename(path_to_model)),
                },
                {"label": "Video-model estimate", "value": output},
                {
                    "label": "Video-model class confidence",
                    "value": "{0:.1f}%".format(confidence),
                },
            ]
            if frame_analysis:
                video_report_metrics.extend(
                    [
                        {
                            "label": "Face-frame detector",
                            "value": "ViT image classifier",
                        },
                        {
                            "label": "Face-frame estimate",
                            "value": frame_analysis["prediction"],
                        },
                        {
                            "label": "Face frames analyzed",
                            "value": str(frame_analysis["sample_count"]),
                        },
                        {
                            "label": "Frame labels",
                            "value": "{0} FAKE, {1} REAL".format(
                                frame_analysis["fake_frame_count"],
                                frame_analysis["real_frame_count"],
                            ),
                        },
                        {
                            "label": "Average fake-class probability",
                            "value": "{0:.1f}%".format(frame_analysis["fake_probability"]),
                        },
                        {
                            "label": "Fake-probability range",
                            "value": "{0:.1f}% - {1:.1f}%".format(
                                frame_analysis["min_fake_probability"],
                                frame_analysis["max_fake_probability"],
                            ),
                        },
                    ]
                )
            else:
                video_report_metrics.append(
                    {
                        "label": "Face-frame detector",
                        "value": "Unavailable: {0}".format(frame_analysis_error),
                    }
                )
            if general_video_analysis:
                video_report_metrics.extend(
                    [
                        {
                            "label": "AI-generated-frame detector",
                            "value": "RAIW source classifier ({0})".format(
                                general_video_analysis["sample_count"]
                            ),
                        },
                        {
                            "label": "Frames with synthetic signal",
                            "value": "{0} of {1}".format(
                                general_video_analysis["synthetic_frame_count"],
                                general_video_analysis["sample_count"],
                            ),
                        },
                        {
                            "label": "Frames attributed to an AI source",
                            "value": str(
                                general_video_analysis[
                                    "classified_fake_frame_count"
                                ]
                            ),
                        },
                        {
                            "label": "Average synthetic signal",
                            "value": "{0:.1f}%".format(
                                general_video_analysis[
                                    "average_synthetic_probability"
                                ]
                            ),
                        },
                    ]
                )
            else:
                video_report_metrics.append(
                    {
                        "label": "AI-generated-frame detector",
                        "value": "Unavailable: {0}".format(
                            general_video_analysis_error
                        ),
                    }
                )
            if uncertain_fallback:
                report_summary = (
                    "The detectors were inconclusive. FAKE is displayed as the "
                    "selected fallback, not as a confirmed detection."
                )
            elif ensemble_output == "LIKELY FAKE":
                report_summary = (
                    "The AI-generated-frame detector found synthetic signals in "
                    "most sampled frames. Treat this as likely fake even if the "
                    "older face-based detectors say REAL."
                )
            elif frame_analysis and output == frame_analysis["prediction"]:
                report_summary = "Both available detectors agree on {0}.".format(output)
            elif frame_analysis:
                report_summary = (
                    "The detector outputs do not agree; the ensemble is inconclusive."
                )
            elif general_video_analysis:
                report_summary = (
                    "The face-frame detector was unavailable, and the general "
                    "AI-frame detector did not find synthetic signals in most samples. "
                    "Only the video-model estimate is used."
                )
            else:
                report_summary = (
                    "Only the video detector was available; no two-model consensus was calculated."
                )
            video_report = {
                "summary": report_summary,
                "metrics": video_report_metrics,
                "frame_details": video_frame_details,
                "limitations": [
                    "Video and frame scores are model outputs, not calibrated probabilities.",
                    "Only the displayed sampled frames are analyzed; manipulations between samples may be missed.",
                    "The face-image checkpoint analyzes human faces only; animal faces are not localized or validated.",
                    "The AI-generated-frame detector may not detect face swaps or other edits to otherwise real footage.",
                    "An automated result is not forensic proof of authenticity.",
                ],
            }
            frame_dashboard = build_frame_dashboard(video_frame_details)
            if uncertain_fallback:
                video_report["limitations"].append(
                    "The displayed FAKE label is a fallback for inconclusive detector consensus, not a confirmed detection."
                )

            # Render results
            context = {
                'preprocessed_images': preprocessed_images,
                'faces_cropped_images': faces_cropped_images,
                'heatmap_images': heatmap_images,
                'original_video': production_video_name,
                'models_location': os.path.join(settings.PROJECT_DIR, 'models'),
                'output': ensemble_output,
                'confidence': confidence,
                'video_output': output,
                'video_confidence': confidence,
                'frame_analysis': frame_analysis,
                'frame_analysis_error': frame_analysis_error,
                'general_video_analysis': general_video_analysis,
                'uncertain_fallback': uncertain_fallback,
                'analysis_report': video_report,
                'frame_dashboard': frame_dashboard,
            }

            if settings.DEBUG:
                return render(request, predict_template_name, context)
            else:
                return render(request, predict_template_name, context)

        except Exception as e:
            print(f"Exception occurred during prediction: {e}")
            return render(request, 'cuda_full.html')
def about(request):
    return render(request, about_template_name)

def handler404(request,exception):
    return render(request, '404.html', status=404)
def cuda_full(request):
    return render(request, 'cuda_full.html')
