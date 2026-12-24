var previewObjectUrl;

$(document).on("change", "#id_upload_video_file", function() {
    var file = this.files[0];
    if (!file) return;
    previewMedia(file);
});

function previewMedia(file) {
    if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = URL.createObjectURL(file);
    var isImage = file.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp)$/i.test(file.name);
    var fileSize = file.size < 1024 * 1024
        ? Math.max(1, Math.round(file.size / 1024)) + " KB"
        : (file.size / (1024 * 1024)).toFixed(1) + " MB";

    if (isImage) {
        $("#videos").hide();
        $("#image_preview").attr("src", previewObjectUrl).show();
        $("#sequence-length-group").hide();
        $("#id_sequence_length").val(20);
    } else {
        $("#image_preview").hide();
        var $source = $("#video_source");
        $source[0].src = previewObjectUrl;
        $source.parent()[0].load();
        $("#videos").show();
        $("#sequence-length-group").show();
    }
    $("#preview-placeholder").hide();
    $("#selected-file-name").text(file.name);
    $("#selected-file-size").text(fileSize + " · Ready to analyze");
    $("#selected-file").css("display", "flex");
    $("#videoUpload").prop("disabled", false);
}

$("#browse-button, #change-file-button").on("click", function() {
    $("#id_upload_video_file").trigger("click");
});

var dropZone = document.getElementById("drop-zone");
if (dropZone) {
    ["dragenter", "dragover"].forEach(function(eventName) {
        dropZone.addEventListener(eventName, function(event) {
            event.preventDefault();
            dropZone.classList.add("dragover");
        });
    });
    ["dragleave", "drop"].forEach(function(eventName) {
        dropZone.addEventListener(eventName, function(event) {
            event.preventDefault();
            dropZone.classList.remove("dragover");
        });
    });
    dropZone.addEventListener("drop", function(event) {
        var file = event.dataTransfer.files[0];
        if (!file) return;
        var transfer = new DataTransfer();
        transfer.items.add(file);
        var input = document.getElementById("id_upload_video_file");
        input.files = transfer.files;
        previewMedia(file);
    });
}

window.addEventListener("beforeunload", function() {
    if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
});

$("form").on("submit", function() {
    $("#videoUpload").prop("disabled", true);
    $("#videoUpload span").text("Processing media...");
});