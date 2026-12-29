# Model Creation
  - You will be able to preprocess the dataset, train a pytorch model of your own, predict on new unseen data using your model.
  

### Note: We Recommend using [Google Colab](https://colab.research.google.com/)  for running the above code.


 ## Dataset 
Some of the dataset we used are listed below:
  - [FaceForensics++](https://github.com/ondyari/FaceForensics)
  - [Celeb-DF](https://github.com/yuezunli/celeb-deepfakeforensics)
  - [Deepfake Detection Challenge](https://www.kaggle.com/c/deepfake-detection-challenge/data)
## Preprocessing
  - Load the dataset
  - Split the video into frames
  - crop the face from each frame
  - save the face cropped video
## Model and train
  - It will load the preprocessed video and labels from a csv file.
  - Create a pytorch model using transfer learning with RestNext50 and LSTM.
  - Split the data into train and test data
  - Train the model
  - Test the model
  - save the model in .pt file

## Fine-tune the image detector

The existing image checkpoint was trained on older data and may miss newer
generators or face-manipulation methods. Fine-tuning requires a current,
correctly labeled image dataset; it cannot learn patterns that are not
represented in the training examples.

Use this folder layout. Keep images from the same person, source video, and
generation run within only one split. For a meaningful test, reserve entire
generators and manipulation sources for validation or test where possible.

```text
dataset/
  train/
    real/
      camera_or_source/
    fake/
      ai_generated/
        generator_name/
      face_manipulated/
        method_or_dataset/
  validation/
    real/
      camera_or_source/
    fake/
      ai_generated/
        generator_name/
      face_manipulated/
        method_or_dataset/
  test/
    real/
      camera_or_source/
    fake/
      ai_generated/
        generator_name/
      face_manipulated/
        method_or_dataset/
```

Each split must include real images and both fake categories. Use a GPU if
available; fine-tuning a ViT on CPU will be slow. From the repository root:

```powershell
& ".\Django Application\venv\Scripts\python.exe" ".\Model Creation\train_image_detector.py" --dataset-dir "D:\path\to\dataset"
```

The script selects checkpoints using validation fake-class F1 (then fake
recall and accuracy), and reports overall and per-fake-category/source metrics
on the held-out test set. In particular, review `false_real_count` and
`fake_recall`; these expose fake images the model still labels real. Results
are evidence for the supplied test data, not a guarantee for unseen generators.

Training writes a separate Hugging Face-compatible checkpoint to
`Django Application/models/image_detector_retrained` and does not replace the
current model. After reviewing the test results, point the app to it with an
absolute path and restart the app:

```powershell
$env:DEEPFAKE_IMAGE_MODEL_DIR = (Resolve-Path ".\Django Application\models\image_detector_retrained").Path
```

The default app model directory remains `Django Application/models/image_detector`.
 ## Predict 
  - Load the saved pytorch model
  - Predict the output based in trained weights.
  
## Helpers 
  - Code in the Helpers might be helpful for performing some important task  like :
    - Converting Json label file to csv label
    - Copying files from one directory to another
    - Remove Audio altered files from Deepfake Detection Challenge dataset
## Helpful Link
  - Preprocessed data
    - [Celeb-DF Fake processed videos](https://drive.google.com/drive/folders/1SxCb_Wr7N4Wsc-uvjUl0i-6PpwYmwN65?usp=sharing)
    - [Celeb-DF Real processed videos](https://drive.google.com/drive/folders/1g97v9JoD3pCKA2TxHe8ZLRe4buX2siCQ?usp=sharing)
    - [FaceForensics++ Real and fake processed videos](https://drive.google.com/drive/folders/1VIIWRLs6VBXRYKODgeOU7i6votLPPxT0?usp=sharing)
    - [DFDC Fake processed videos](https://drive.google.com/drive/folders/1yz3DBeFJvZ_QzWsyY7EwBNm7fx4MiOfF?usp=sharing)
    - [DFDC Real processed videos](https://drive.google.com/drive/folders/1wN3ZOd0WihthEeH__Lmj_ENhoXJN6U11?usp=sharing)
    
    **Note:** Labels for all the above preprocessed data is under `/label/Gobal_metadata.csv`

  - Trained Models
    - You can just download our [trained models](https://drive.google.com/drive/folders/1UX8jXUXyEjhLLZ38tcgOwGsZ6XFSLDJ-?usp=sharing) and run the predict file for prediction.
    
   ***If you need any help regarding the please contact us. We will be happy to help***
