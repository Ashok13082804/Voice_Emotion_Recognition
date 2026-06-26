let mediaRecorder;
let audioChunks = [];
let audioCtx;
let analyser;
let canvasCtx;
let animationId;

// Elements
const startBtn = document.getElementById('start-btn');
const stopBtn = document.getElementById('stop-btn');
const statusText = document.getElementById('record-status');
const audioPreview = document.getElementById('audio-preview');
const previewContainer = document.getElementById('audio-preview-container');
const recordForm = document.getElementById('record-form');
const recordBlobInput = document.getElementById('record-blob');
const visualizerCanvas = document.getElementById('visualizer');

// Initialize Web Audio API Visualizer
if (visualizerCanvas) {
    canvasCtx = visualizerCanvas.getContext('2d');
    // Set proper resolution for canvas
    visualizerCanvas.width = visualizerCanvas.parentElement.clientWidth;
    visualizerCanvas.height = 120;
    
    // Resize handler
    window.addEventListener('resize', () => {
        visualizerCanvas.width = visualizerCanvas.parentElement.clientWidth;
    });
}

// Start Recording Handler
if (startBtn) {
    startBtn.addEventListener('click', async () => {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            
            // Setup Web Audio nodes for live visualizer
            audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            const source = audioCtx.createMediaStreamSource(stream);
            analyser = audioCtx.createAnalyser();
            analyser.fftSize = 256;
            source.connect(analyser);
            
            // Begin canvas draw loop
            drawWaveform();
            
            // Set mime types to record correctly
            let options = { mimeType: 'audio/webm' };
            if (!MediaRecorder.isTypeSupported('audio/webm')) {
                options = { mimeType: 'audio/ogg' };
            }
            if (!MediaRecorder.isTypeSupported('audio/ogg')) {
                options = { mimeType: 'audio/mp4' };
            }
            if (!MediaRecorder.isTypeSupported('audio/mp4')) {
                options = {}; // browser default
            }

            mediaRecorder = new MediaRecorder(stream, options);
            audioChunks = [];

            mediaRecorder.ondataavailable = (event) => {
                if (event.data.size > 0) {
                    audioChunks.push(event.data);
                }
            };

            mediaRecorder.onstop = () => {
                const mimeType = mediaRecorder.mimeType || 'audio/webm';
                const extension = mimeType.includes('mp4') ? '.mp4' : (mimeType.includes('ogg') ? '.ogg' : '.wav');
                
                const audioBlob = new Blob(audioChunks, { type: mimeType });
                const audioUrl = URL.createObjectURL(audioBlob);
                
                audioPreview.src = audioUrl;
                previewContainer.classList.remove('d-none');
                recordForm.classList.remove('d-none');

                // Populate File input for Flask forms upload
                const file = new File([audioBlob], `recording${extension}`, { type: mimeType });
                const dataTransfer = new DataTransfer();
                dataTransfer.items.add(file);
                recordBlobInput.files = dataTransfer.files;

                // Update Audio Metadata UI fields
                displayAudioMetadata(file);

                statusText.innerText = "Recording finished! Review your waveform and submit.";
                statusText.classList.remove('text-danger');
            };

            mediaRecorder.start();

            startBtn.classList.add('d-none');
            stopBtn.classList.remove('d-none');
            stopBtn.classList.add('record-btn-active');
            statusText.innerText = "Recording voice... Speak into your microphone.";
            statusText.classList.add('text-danger');
            
        } catch (err) {
            console.error('Error starting audio recording:', err);
            statusText.innerText = "Error: Microphone access denied or unsupported browser.";
            statusText.classList.add('text-danger');
        }
    });

    stopBtn.addEventListener('click', () => {
        if (mediaRecorder && mediaRecorder.state !== 'inactive') {
            mediaRecorder.stop();
            mediaRecorder.stream.getTracks().forEach(track => track.stop());
        }
        
        // Stop audio context visualization
        if (audioCtx && audioCtx.state !== 'closed') {
            audioCtx.close();
        }
        cancelAnimationFrame(animationId);
        
        stopBtn.classList.add('d-none');
        stopBtn.classList.remove('record-btn-active');
        startBtn.classList.remove('d-none');
    });
}

// Draw static center line initially
if (visualizerCanvas && canvasCtx) {
    clearVisualizer();
}

function clearVisualizer() {
    canvasCtx.fillStyle = 'rgba(248, 250, 252, 0.05)';
    canvasCtx.fillRect(0, 0, visualizerCanvas.width, visualizerCanvas.height);
    canvasCtx.lineWidth = 2;
    canvasCtx.strokeStyle = 'rgba(99, 102, 241, 0.3)';
    canvasCtx.beginPath();
    canvasCtx.moveTo(0, visualizerCanvas.height / 2);
    canvasCtx.lineTo(visualizerCanvas.width, visualizerCanvas.height / 2);
    canvasCtx.stroke();
}

function drawWaveform() {
    if (!analyser || !canvasCtx) return;
    
    const bufferLength = analyser.frequencyBinCount;
    const timeData = new Uint8Array(bufferLength);
    const freqData = new Uint8Array(bufferLength);
    
    const draw = () => {
        animationId = requestAnimationFrame(draw);
        
        analyser.getByteTimeDomainData(timeData);
        analyser.getByteFrequencyData(freqData);
        
        // Match theme backgrounds
        const isDark = document.body.parentElement.getAttribute('data-theme') === 'dark';
        canvasCtx.fillStyle = isDark ? '#111827' : '#f8fafc';
        canvasCtx.fillRect(0, 0, visualizerCanvas.width, visualizerCanvas.height);
        
        // 1. Draw soft vertical frequency reflection bars in background
        const barWidth = (visualizerCanvas.width / (bufferLength / 2)) * 1.5;
        let barX = 0;
        for (let i = 0; i < bufferLength / 2; i++) {
            const val = freqData[i];
            const percent = val / 255.0;
            const height = percent * visualizerCanvas.height * 0.8;
            
            const grad = canvasCtx.createLinearGradient(0, visualizerCanvas.height, 0, visualizerCanvas.height - height);
            grad.addColorStop(0, 'rgba(99, 102, 241, 0.01)');
            grad.addColorStop(1, isDark ? 'rgba(16, 185, 129, 0.18)' : 'rgba(16, 185, 129, 0.22)');
            
            canvasCtx.fillStyle = grad;
            canvasCtx.fillRect(barX, visualizerCanvas.height - height, barWidth - 1, height);
            barX += barWidth;
        }
        
        // 2. Draw central oscilloscopic waveform line
        canvasCtx.lineWidth = 3;
        canvasCtx.strokeStyle = '#6366f1'; // Indigo accent
        canvasCtx.shadowBlur = 4;
        canvasCtx.shadowColor = 'rgba(99, 102, 241, 0.4)';
        canvasCtx.beginPath();
        
        const sliceWidth = visualizerCanvas.width * 1.0 / bufferLength;
        let x = 0;
        
        for (let i = 0; i < bufferLength; i++) {
            const v = timeData[i] / 128.0;
            const y = v * visualizerCanvas.height / 2;
            
            if (i === 0) {
                canvasCtx.moveTo(x, y);
            } else {
                canvasCtx.lineTo(x, y);
            }
            x += sliceWidth;
        }
        
        canvasCtx.lineTo(visualizerCanvas.width, visualizerCanvas.height / 2);
        canvasCtx.stroke();
        canvasCtx.shadowBlur = 0; // reset glow
    };
    
    draw();
}

// Display File Upload Metadata details
const fileUploadInput = document.getElementById('audio-upload');
if (fileUploadInput) {
    fileUploadInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            displayAudioMetadata(file);
            previewContainer.classList.add('d-none'); // Hide mic recording preview
        }
    });
}

function displayAudioMetadata(file) {
    const durationField = document.getElementById('meta-duration');
    const sizeField = document.getElementById('meta-size');
    const formatField = document.getElementById('meta-format');
    const metaContainer = document.getElementById('meta-container');
    
    if (metaContainer) {
        metaContainer.classList.remove('d-none');
    }
    
    if (sizeField) {
        const sizeMb = file.size / (1024 * 1024);
        sizeField.innerText = `${sizeMb.toFixed(2)} MB`;
    }
    
    if (formatField) {
        formatField.innerText = file.name.split('.').pop().toUpperCase();
    }
    
    // Estimate duration using Web Audio API decoding (offline friendly)
    if (durationField) {
        durationField.innerText = "Calculating...";
        const reader = new FileReader();
        reader.onload = function(e) {
            const tempCtx = new (window.AudioContext || window.webkitAudioContext)();
            tempCtx.decodeAudioData(e.target.result, function(buffer) {
                durationField.innerText = `${buffer.duration.toFixed(2)} seconds`;
                tempCtx.close();
            }, function(err) {
                durationField.innerText = "N/A (unsupported header)";
                tempCtx.close();
            });
        };
        reader.readAsArrayBuffer(file);
    }
}

// Dark/Light Mode Theme Toggle
const themeToggle = document.getElementById('theme-toggle');
if (themeToggle) {
    themeToggle.addEventListener('click', () => {
        const currentTheme = document.documentElement.getAttribute('data-theme');
        const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
        document.documentElement.setAttribute('data-theme', newTheme);
        localStorage.setItem('theme', newTheme);
        
        // Refresh canvas baseline representation
        if (visualizerCanvas && !mediaRecorder) {
            clearVisualizer();
        }
        
        // Change toggle button icon
        const icon = themeToggle.querySelector('i');
        if (icon) {
            if (newTheme === 'dark') {
                icon.className = 'fas fa-sun';
            } else {
                icon.className = 'fas fa-moon';
            }
        }
    });
    
    // Apply saved theme on start
    const savedTheme = localStorage.getItem('theme') || 'light';
    document.documentElement.setAttribute('data-theme', savedTheme);
    const icon = themeToggle.querySelector('i');
    if (icon) {
        icon.className = savedTheme === 'dark' ? 'fas fa-sun' : 'fas fa-moon';
    }
}

// Password Strength Meter
const pwdInput = document.getElementById('password');
const strengthMeter = document.getElementById('strength-bar');
const strengthText = document.getElementById('strength-text');

if (pwdInput && strengthMeter && strengthText) {
    pwdInput.addEventListener('input', () => {
        const val = pwdInput.value;
        let score = 0;
        
        if (val.length >= 8) score++;
        if (/[A-Z]/.test(val)) score++;
        if (/[a-z]/.test(val)) score++;
        if (/[0-9]/.test(val)) score++;
        if (/[^A-Za-z0-9]/.test(val)) score++;
        
        let strength = "Very Weak";
        let color = "bg-danger";
        let width = "20%";
        
        if (score === 2) {
            strength = "Weak";
            color = "bg-warning";
            width = "40%";
        } else if (score === 3) {
            strength = "Medium";
            color = "bg-info";
            width = "60%";
        } else if (score === 4) {
            strength = "Strong";
            color = "bg-primary";
            width = "80%";
        } else if (score === 5) {
            strength = "Very Strong";
            color = "bg-success";
            width = "100%";
        }
        
        strengthMeter.style.width = width;
        strengthMeter.className = `progress-bar ${color}`;
        strengthText.innerText = `Strength: ${strength}`;
    });
}
