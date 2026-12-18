document.addEventListener("DOMContentLoaded", function () {
    // 1. Mobile sidebar toggle
    const sidebar = document.getElementById("appSidebar");
    const backdrop = document.getElementById("sidebarBackdrop");
    const toggleBtn = document.getElementById("sidebarToggleBtn");

    function closeSidebar() {
        if (sidebar) sidebar.classList.remove("open");
        if (backdrop) backdrop.classList.remove("show");
    }

    if (toggleBtn && sidebar && backdrop) {
        toggleBtn.addEventListener("click", function () {
            sidebar.classList.toggle("open");
            backdrop.classList.toggle("show");
        });
        backdrop.addEventListener("click", closeSidebar);
    }

    // 2. Drag-and-drop & preview on Upload page
    const dropzone = document.getElementById("dropzoneArea");
    const fileInput = document.getElementById("imageFileInput");
    const browseBtn = document.getElementById("browseImageBtn");
    const previewContainer = document.getElementById("previewContainer");
    const previewImage = document.getElementById("imagePreviewElement");
    const fileMetaText = document.getElementById("fileMetaText");
    const clientErrorBox = document.getElementById("uploadClientError");
    const analyzeBtn = document.getElementById("analyzeSubmitBtn");
    const uploadForm = document.getElementById("uploadInspectForm");
    const clearBtn = document.getElementById("clearSelectedBtn");

    const allowedExts = ["jpg", "jpeg", "png"];
    const maxBytes = 10 * 1024 * 1024; // 10 MB

    function showClientError(message) {
        if (!clientErrorBox) return;
        clientErrorBox.textContent = message;
        clientErrorBox.classList.remove("d-none");
    }

    function clearClientError() {
        if (!clientErrorBox) return;
        clientErrorBox.textContent = "";
        clientErrorBox.classList.add("d-none");
    }

    function resetSelection() {
        if (fileInput) fileInput.value = "";
        if (previewContainer) previewContainer.classList.add("d-none");
        if (previewImage) previewImage.src = "";
        if (fileMetaText) fileMetaText.textContent = "";
        if (analyzeBtn) analyzeBtn.disabled = true;
        clearClientError();
    }

    function handleSelectedFile(file) {
        clearClientError();
        if (!file) {
            resetSelection();
            return;
        }

        const ext = file.name.split(".").pop().toLowerCase();
        if (!allowedExts.includes(ext)) {
            resetSelection();
            showClientError("Invalid file type. Only JPG, JPEG, and PNG images are supported.");
            return;
        }

        if (file.size === 0) {
            resetSelection();
            showClientError("The selected image file is empty.");
            return;
        }

        if (file.size > maxBytes) {
            resetSelection();
            showClientError("Image exceeds the 10 MB maximum upload limit.");
            return;
        }

        const reader = new FileReader();
        reader.onload = function (event) {
            const imgObj = new Image();
            imgObj.onload = function () {
                if (previewImage) previewImage.src = event.target.result;
                if (previewContainer) previewContainer.classList.remove("d-none");
                if (fileMetaText) {
                    const sizeKb = (file.size / 1024).toFixed(1);
                    fileMetaText.textContent = `${file.name} • ${imgObj.width}×${imgObj.height}px • ${sizeKb} KB`;
                }
                if (analyzeBtn) analyzeBtn.disabled = false;
            };
            imgObj.onerror = function () {
                resetSelection();
                showClientError("Could not decode the selected file as a valid image.");
            };
            imgObj.src = event.target.result;
        };
        reader.readAsDataURL(file);
    }

    if (browseBtn && fileInput) {
        browseBtn.addEventListener("click", function (e) {
            e.stopPropagation();
            fileInput.click();
        });
    }

    if (dropzone && fileInput) {
        dropzone.addEventListener("click", function () {
            fileInput.click();
        });

        dropzone.addEventListener("dragover", function (e) {
            e.preventDefault();
            dropzone.classList.add("dragover");
        });

        dropzone.addEventListener("dragleave", function () {
            dropzone.classList.remove("dragover");
        });

        dropzone.addEventListener("drop", function (e) {
            e.preventDefault();
            dropzone.classList.remove("dragover");
            const files = e.dataTransfer.files;
            if (files && files.length > 0) {
                const dataTransfer = new DataTransfer();
                dataTransfer.items.add(files[0]);
                fileInput.files = dataTransfer.files;
                handleSelectedFile(files[0]);
            }
        });

        fileInput.addEventListener("change", function () {
            if (fileInput.files && fileInput.files.length > 0) {
                handleSelectedFile(fileInput.files[0]);
            } else {
                resetSelection();
            }
        });
    }

    if (clearBtn) {
        clearBtn.addEventListener("click", resetSelection);
    }

    if (uploadForm && analyzeBtn) {
        uploadForm.addEventListener("submit", function (e) {
            if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
                e.preventDefault();
                showClientError("Please select or drag-and-drop an image before analyzing.");
                return;
            }
            analyzeBtn.disabled = true;
            analyzeBtn.innerHTML =
                '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Analyzing with EfficientNet-B0...';
        });
    }

    // 3. Delete confirmation modal on History page
    const deleteModal = document.getElementById("deleteRecordModal");
    if (deleteModal) {
        deleteModal.addEventListener("show.bs.modal", function (event) {
            const triggerBtn = event.relatedTarget;
            if (!triggerBtn) return;
            const deleteUrl = triggerBtn.getAttribute("data-delete-url");
            const imageName = triggerBtn.getAttribute("data-image-name");
            const form = document.getElementById("deleteRecordForm");
            const nameSpan = document.getElementById("deleteRecordName");
            if (form && deleteUrl) form.setAttribute("action", deleteUrl);
            if (nameSpan && imageName) nameSpan.textContent = imageName;
        });
    }

    // 4. Grad-CAM view switcher on Results page
    const sideBySideToggle = document.getElementById("toggleComparisonViewBtn");
    const splitGrid = document.getElementById("gradcamSplitGrid");
    const matplotlibFigure = document.getElementById("gradcamMatplotlibBox");
    if (sideBySideToggle && splitGrid && matplotlibFigure) {
        sideBySideToggle.addEventListener("click", function () {
            const showingMatplotlib = !matplotlibFigure.classList.contains("d-none");
            if (showingMatplotlib) {
                matplotlibFigure.classList.add("d-none");
                splitGrid.classList.remove("d-none");
                sideBySideToggle.innerHTML = '<i class="bi bi-layout-split me-1"></i> Matplotlib Colorbar Figure';
            } else {
                splitGrid.classList.add("d-none");
                matplotlibFigure.classList.remove("d-none");
                sideBySideToggle.innerHTML = '<i class="bi bi-grid-1x2 me-1"></i> Interactive Side-by-Side';
            }
        });
    }
});
