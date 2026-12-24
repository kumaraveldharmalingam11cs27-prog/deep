from django import forms

class VideoUploadForm(forms.Form):

    upload_video_file = forms.FileField(
        label="Select Video or Image",
        required=True,
        widget=forms.FileInput(attrs={"accept": "video/*,image/*"}),
    )
    sequence_length = forms.IntegerField(label="Sequence Length", required=False)
