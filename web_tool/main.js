const API_BASE_URL = window.location.origin;
const recorder = new AudioRecorder();

// Audio context and buffers
let audioContext = null;
let audioBuffers = [];
let currentAudioPath = null;
let ws = null;
let reconnectTimer = null;
let leavingPage = false;
// TTS messages are handled one at a time, in the order they arrive.
let messageQueue = Promise.resolve();
let connectionId = 0;
let generationFailed = false;

// DOM Elements
const startRecordingBtn = document.getElementById('startRecording');
const stopRecordingBtn = document.getElementById('stopRecording');
const transcriptionArea = document.getElementById('transcription');
const asrStatus = document.getElementById('asrStatus');
const ttsInput = document.getElementById('ttsInput');
const generateSpeechBtn = document.getElementById('generateSpeech');
const ttsStatus = document.getElementById('ttsStatus');
const audioPlayer = document.getElementById('audioPlayer');
const downloadAudioBtn = document.getElementById('downloadAudio');
const audioFileInput = document.getElementById('audioFileInput');
const uploadAudioBtn = document.getElementById('uploadAudio');

function setStatus(element, message, type = '') {
    element.textContent = message;
    element.className = type ? `status ${type}` : 'status';
}

async function transcribe(formData) {
    const response = await fetch(`${API_BASE_URL}/asr`, {
        method: 'POST',
        body: formData
    });
    const data = await response.json().catch(() => null);

    if (!response.ok) {
        throw new Error(data?.error || `ASR request failed (HTTP ${response.status})`);
    }
    if (typeof data?.text !== 'string') {
        throw new Error('Invalid response from the ASR service');
    }
    return data.text;
}

// File upload handler with format conversion
uploadAudioBtn.addEventListener('click', async () => {
    const file = audioFileInput.files[0];
    if (!file) {
        setStatus(asrStatus, 'Please select an audio file', 'error');
        return;
    }

    let decodeContext = null;
    try {
        setStatus(asrStatus, 'Processing audio file...');

        // Convert audio to WAV format
        decodeContext = new (window.AudioContext || window.webkitAudioContext)();
        const arrayBuffer = await file.arrayBuffer();
        const audioBuffer = await decodeContext.decodeAudioData(arrayBuffer);

        // Create WAV file
        const wavBuffer = await audioBufferToWav(audioBuffer);
        const wavBlob = new Blob([wavBuffer], { type: 'audio/wav' });

        const formData = new FormData();
        formData.append('file', wavBlob, 'recording.wav');

        transcriptionArea.value = await transcribe(formData);
        setStatus(asrStatus, 'Transcription complete!', 'success');
    } catch (error) {
        setStatus(asrStatus, 'Error: ' + error.message, 'error');
    } finally {
        // Browsers only allow a handful of open audio contexts.
        if (decodeContext) {
            decodeContext.close();
        }
    }
});

// Recording handlers
startRecordingBtn.addEventListener('click', async () => {
    startRecordingBtn.disabled = true;
    try {
        setStatus(asrStatus, 'Starting recording...');
        await recorder.start();
        stopRecordingBtn.disabled = false;
        setStatus(asrStatus, 'Recording...');
    } catch (error) {
        startRecordingBtn.disabled = false;
        setStatus(asrStatus, 'Error starting recording: ' + error.message, 'error');
    }
});

stopRecordingBtn.addEventListener('click', async () => {
    stopRecordingBtn.disabled = true;
    try {
        const audioBlob = await recorder.stop();
        startRecordingBtn.disabled = false;
        setStatus(asrStatus, 'Processing audio...');

        // Send to ASR endpoint
        const formData = new FormData();
        formData.append('file', audioBlob);

        transcriptionArea.value = await transcribe(formData);
        setStatus(asrStatus, 'Transcription complete!', 'success');
    } catch (error) {
        startRecordingBtn.disabled = false;
        setStatus(asrStatus, 'Error: ' + error.message, 'error');
    }
});

// TTS handlers
function resetGeneration() {
    audioBuffers = [];
    generationFailed = false;
}

async function loadAudioPart(response) {
    if (generationFailed) return;
    setStatus(ttsStatus, 'Generating audio...');

    try {
        // The server may send a path with either separator.
        const fileName = response.audioPath.split(/[\\/]/).pop();

        // Use retry mechanism for fetching audio
        const audioResponse = await fetchWithRetry(
            `${API_BASE_URL}/cache/${encodeURIComponent(fileName)}`
        );
        const arrayBuffer = await audioResponse.arrayBuffer();

        if (arrayBuffer.byteLength === 0) {
            throw new Error('Empty audio data received');
        }

        // Decoding works on a suspended context, so there is no need to resume it.
        audioBuffers.push(await audioContext.decodeAudioData(arrayBuffer));
    } catch (error) {
        console.error('Error loading audio:', error);
        setStatus(ttsStatus, 'Error loading audio: ' + error.message, 'error');
        generationFailed = true;
    }
}

async function finishGeneration() {
    // A failed part leaves its error on screen instead of playing partial audio.
    if (generationFailed) return;

    if (audioBuffers.length === 0) {
        setStatus(ttsStatus, 'Error: no audio was generated', 'error');
        return;
    }

    try {
        // Combine all audio buffers
        const targetSampleRate = 16000;
        const totalLength = audioBuffers.reduce((acc, buffer) => {
            // Calculate resampled length if needed
            const ratio = targetSampleRate / buffer.sampleRate;
            return acc + Math.ceil(buffer.length * ratio);
        }, 0);

        const combinedBuffer = audioContext.createBuffer(
            1,  // mono
            totalLength,
            targetSampleRate
        );

        let offset = 0;
        for (const buffer of audioBuffers) {
            // Resample if needed
            let channelData = buffer.getChannelData(0);
            if (buffer.sampleRate !== targetSampleRate) {
                channelData = await resampleAudio(channelData, buffer.sampleRate, targetSampleRate);
            }
            combinedBuffer.copyToChannel(channelData, 0, offset);
            offset += channelData.length;
        }

        // Convert to WAV for download
        const wavBlob = new Blob([await audioBufferToWav(combinedBuffer)], { type: 'audio/wav' });
        const audioUrl = URL.createObjectURL(wavBlob);
        const previousUrl = currentAudioPath;

        // Update audio player
        audioPlayer.src = audioUrl;
        audioPlayer.load();
        downloadAudioBtn.disabled = false;

        // Store for download
        currentAudioPath = audioUrl;
        if (previousUrl) {
            URL.revokeObjectURL(previousUrl);
        }

        setStatus(ttsStatus, 'Audio generated successfully!', 'success');
    } catch (error) {
        console.error('Error combining audio:', error);
        setStatus(ttsStatus, 'Error combining audio: ' + error.message, 'error');
    }
}

async function handleTtsMessage(data) {
    const response = JSON.parse(data);

    if (response.status === 'partial') {
        await loadAudioPart(response);
    } else if (response.status === 'complete') {
        await finishGeneration();
        resetGeneration();
    } else if (response.status === 'error') {
        setStatus(ttsStatus, 'Error: ' + response.message, 'error');
        resetGeneration();
    }
}

function connectWebSocket() {
    if (ws && (ws.readyState === WebSocket.CONNECTING || ws.readyState === WebSocket.OPEN)) {
        return;
    }
    clearTimeout(reconnectTimer);

    const wsProtocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const socket = new WebSocket(`${wsProtocol}://${window.location.host}/tts-ws`);
    ws = socket;

    socket.onopen = () => {
        console.log('WebSocket connected');
        generateSpeechBtn.disabled = false;
        setStatus(ttsStatus, 'Connected to TTS service', 'success');

        // Initialize AudioContext if needed
        if (!audioContext) {
            audioContext = new (window.AudioContext || window.webkitAudioContext)();
        }
    };

    socket.onmessage = (event) => {
        const receivedOn = connectionId;
        messageQueue = messageQueue
            .then(() => {
                // Ignore what is left over from a connection that has closed.
                if (receivedOn === connectionId) {
                    return handleTtsMessage(event.data);
                }
            })
            .catch((error) => {
                console.error('Error handling TTS message:', error);
                setStatus(ttsStatus, 'Error: ' + error.message, 'error');
            });
    };

    socket.onclose = () => {
        console.log('WebSocket disconnected');
        connectionId += 1;
        resetGeneration();
        if (leavingPage) return;

        // Audio that was already generated stays playable and downloadable.
        generateSpeechBtn.disabled = true;
        setStatus(ttsStatus, 'Disconnected. Trying to reconnect...', 'error');
        clearTimeout(reconnectTimer);
        reconnectTimer = setTimeout(connectWebSocket, 5000);
    };

    socket.onerror = (error) => {
        console.error('WebSocket error:', error);
        setStatus(ttsStatus, 'Connection error. Retrying...', 'error');
    };
}

// Convert AudioBuffer to WAV with specific format requirements
async function audioBufferToWav(buffer) {
    // Resample to 16kHz if needed
    let audioData = buffer.getChannelData(0);
    if (buffer.sampleRate !== 16000) {
        audioData = await resampleAudio(audioData, buffer.sampleRate, 16000);
    }
    
    const numChannels = 1; // Mono
    const sampleRate = 16000;
    const format = 1; // PCM
    const bitDepth = 16;
    
    const dataLength = audioData.length * (bitDepth / 8);
    const headerLength = 44;
    const totalLength = headerLength + dataLength;
    
    const arrayBuffer = new ArrayBuffer(totalLength);
    const view = new DataView(arrayBuffer);
    
    // Write WAV header
    writeString(view, 0, 'RIFF');
    view.setUint32(4, totalLength - 8, true);
    writeString(view, 8, 'WAVE');
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, format, true);
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * numChannels * (bitDepth / 8), true);
    view.setUint16(32, numChannels * (bitDepth / 8), true);
    view.setUint16(34, bitDepth, true);
    writeString(view, 36, 'data');
    view.setUint32(40, dataLength, true);
    
    // Write audio data
    floatTo16BitPCM(view, 44, audioData);
    
    return arrayBuffer;
}

function resampleAudio(audioData, originalSampleRate, targetSampleRate) {
    const ratio = targetSampleRate / originalSampleRate;
    const newLength = Math.round(audioData.length * ratio);
    const result = new Float32Array(newLength);
    
    for (let i = 0; i < newLength; i++) {
        const position = i / ratio;
        const index = Math.floor(position);
        const fraction = position - index;
        
        if (index + 1 < audioData.length) {
            result[i] = audioData[index] * (1 - fraction) + audioData[index + 1] * fraction;
        } else {
            result[i] = audioData[index];
        }
    }
    
    return result;
}

function writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
    }
}

function floatTo16BitPCM(view, offset, input) {
    for (let i = 0; i < input.length; i++, offset += 2) {
        const s = Math.max(-1, Math.min(1, input[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }
}

generateSpeechBtn.addEventListener('click', () => {
    const text = ttsInput.value.trim();
    if (!text) {
        setStatus(ttsStatus, 'Please enter some text', 'error');
        return;
    }

    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ text }));
        setStatus(ttsStatus, 'Generating audio...');
    } else {
        setStatus(ttsStatus, 'Connection lost. Reconnecting...', 'error');
        connectWebSocket();
    }
});

downloadAudioBtn.addEventListener('click', () => {
    if (currentAudioPath) {
        const link = document.createElement('a');
        link.href = currentAudioPath;
        link.download = `combined_audio_${Date.now()}.wav`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    }
});

// Clean up resources when leaving the page
window.addEventListener('pagehide', (event) => {
    leavingPage = true;
    clearTimeout(reconnectTimer);
    if (ws) {
        ws.close();
    }
    // A page kept in the back/forward cache may be shown again.
    if (event.persisted) return;

    if (audioContext) {
        audioContext.close();
    }
    // Clean up any blob URLs
    if (currentAudioPath) {
        URL.revokeObjectURL(currentAudioPath);
    }
});

window.addEventListener('pageshow', (event) => {
    if (event.persisted) {
        leavingPage = false;
        ws = null;
        connectWebSocket();
    }
});

// Initialize WebSocket connection
connectWebSocket();

async function fetchWithRetry(url, maxRetries = 3, retryDelay = 1000) {
    for (let i = 0; i < maxRetries; i++) {
        try {
            const response = await fetch(url);
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            return response;
        } catch (error) {
            if (i === maxRetries - 1) throw error;
            await new Promise(resolve => setTimeout(resolve, retryDelay));
        }
    }
}