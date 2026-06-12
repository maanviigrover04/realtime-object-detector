import React, { useState, useEffect, useRef } from 'react';
import { Upload, Play, RefreshCw, Plus } from 'lucide-react';

const API_BASE_URL = 'http://localhost:8000';
const WS_BASE_URL = 'ws://localhost:8000';

function App() {
  const [file, setFile] = useState(null);
  const [fileId, setFileId] = useState(null);
  const [processing, setProcessing] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  
  // Settings
  const [availableClasses, setAvailableClasses] = useState([]);
  const [selectedClasses, setSelectedClasses] = useState(['person']);
  const [confidence, setConfidence] = useState(0.35);
  const [minArea, setMinArea] = useState(800);
  const [motionSensitivity, setMotionSensitivity] = useState(500);
  const [keepalive, setKeepalive] = useState(5);
  const [countingMode, setCountingMode] = useState("Frame-Based (Whole Frame)");
  const [maxMissing, setMaxMissing] = useState(30);
  const [lineOrientation, setLineOrientation] = useState("Horizontal");
  const [linePosition, setLinePosition] = useState(50);
  
  const initialMetrics = {
    video_second: 0, objects_in_frame: 0, fps: 0, total_unique: 0,
    total_entered: 0, total_exited: 0, motion_score: 0, frames_skipped: 0, frames_processed: 0
  };
  const [metrics, setMetrics] = useState(initialMetrics);
  
  const [imageSrc, setImageSrc] = useState(null);
  const wsRef = useRef(null);
  const debounceTimerRef = useRef(null);

  useEffect(() => {
    fetch(`${API_BASE_URL}/classes`)
      .then(res => res.json())
      .then(data => setAvailableClasses(data.classes))
      .catch(err => {
        console.error(err);
        setErrorMsg("Could not connect to the backend. Is it running on port 8000?");
      });
  }, []);

  // Auto-reprocess when settings change
  useEffect(() => {
    if (fileId) {
      if (debounceTimerRef.current) clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = setTimeout(() => {
        // If already processing, close current connection to restart
        if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.close();
        }
        connectWebSocket(fileId);
      }, 800); // 800ms debounce
    }
  }, [confidence, minArea, motionSensitivity, keepalive, countingMode, maxMissing, lineOrientation, linePosition, selectedClasses]);

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      setFile(e.target.files[0]);
      setErrorMsg("");
    }
  };

  const resetUpload = () => {
    setFile(null);
    setFileId(null);
    setImageSrc(null);
    setMetrics(initialMetrics);
    setProcessing(false);
    if (wsRef.current) wsRef.current.close();
  };

  const startProcessing = async () => {
    if (!file) {
      setErrorMsg("Please select a video file first.");
      return;
    }
    setProcessing(true);
    setErrorMsg("");
    setImageSrc(null);
    setMetrics(initialMetrics);
    
    const formData = new FormData();
    formData.append("file", file);
    
    try {
      const res = await fetch(`${API_BASE_URL}/upload`, {
        method: "POST",
        body: formData
      });
      if (!res.ok) {
        throw new Error(`Upload failed with status ${res.status}`);
      }
      const data = await res.json();
      setFileId(data.file_id);
      connectWebSocket(data.file_id);
    } catch (err) {
      console.error(err);
      setErrorMsg("Upload failed: " + err.message);
      setProcessing(false);
    }
  };

  const connectWebSocket = (id) => {
    setProcessing(true);
    wsRef.current = new WebSocket(`${WS_BASE_URL}/ws/process/${id}`);
    
    wsRef.current.onopen = () => {
      const config = {
        confidence_threshold: confidence,
        min_area: minArea,
        motion_threshold: motionSensitivity,
        keepalive_seconds: keepalive,
        counting_mode: countingMode,
        max_missing_seconds: maxMissing,
        line_orientation: lineOrientation,
        line_position: linePosition,
        selected_classes: selectedClasses
      };
      wsRef.current.send(JSON.stringify(config));
    };

    wsRef.current.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.error) {
        setErrorMsg("Backend Error: " + msg.error);
        setProcessing(false);
      } else if (msg.type === "frame") {
        setImageSrc(msg.image);
        setMetrics(msg.metrics);
      } else if (msg.type === "skip") {
        setMetrics(prev => ({ ...prev, ...msg.metrics }));
      } else if (msg.type === "done") {
        setProcessing(false);
      }
    };
    
    wsRef.current.onerror = (err) => {
      console.error("WebSocket error:", err);
      setErrorMsg("WebSocket connection failed. Ensure backend is running.");
      setProcessing(false);
    };
    
    wsRef.current.onclose = () => {
      setProcessing(false);
    };
  };

  const MetricCard = ({ label, value }) => (
    <div className="bg-secondary p-4 rounded shadow">
      <div className="text-sm text-gray-400 mb-1">{label}</div>
      <div className="text-2xl font-semibold">{value}</div>
    </div>
  );

  return (
    <div className="flex h-screen overflow-hidden">
      {/* Sidebar */}
      <div className="w-80 bg-secondary overflow-y-auto p-6 border-r border-gray-700">
        <h2 className="text-xl font-bold mb-2">Settings</h2>
        <p className="text-sm text-gray-400 mb-6">Configure the detection model below.</p>
        
        <div className="mb-6">
          <label className="block text-sm mb-1">Select classes to detect:</label>
          <p className="text-xs text-gray-400 mb-2">Hold Ctrl (Windows) or Cmd (Mac) to select multiple.</p>
          <select 
            multiple 
            value={selectedClasses} 
            onChange={e => setSelectedClasses(Array.from(e.target.selectedOptions, option => option.value))}
            className="w-full bg-[#0e1117] border border-gray-600 rounded p-2 h-40 overflow-y-auto text-sm focus:outline-none focus:border-primary"
          >
            {availableClasses.map(cls => (
              <option key={cls} value={cls} className="p-1 hover:bg-gray-700">{cls}</option>
            ))}
          </select>
        </div>

        <div className="mb-6 border-t border-gray-600 pt-4">
          <h3 className="font-semibold mb-3">Detection Settings</h3>
          <label className="block text-sm mb-1">Confidence Threshold ({confidence})</label>
          <input type="range" min="0.1" max="1.0" step="0.05" value={confidence} onChange={e => setConfidence(parseFloat(e.target.value))} className="w-full mb-4"/>
          
          <label className="block text-sm mb-1">Min Detection Area ({minArea} px)</label>
          <input type="range" min="100" max="5000" step="100" value={minArea} onChange={e => setMinArea(parseInt(e.target.value))} className="w-full"/>
        </div>

        <div className="mb-6 border-t border-gray-600 pt-4">
          <h3 className="font-semibold mb-3">Frame Sampling</h3>
          <label className="block text-sm mb-1">Motion Sensitivity ({motionSensitivity})</label>
          <input type="range" min="100" max="3000" step="100" value={motionSensitivity} onChange={e => setMotionSensitivity(parseInt(e.target.value))} className="w-full mb-4"/>
          
          <label className="block text-sm mb-1">Keepalive Every ({keepalive} sec)</label>
          <input type="range" min="1" max="10" step="1" value={keepalive} onChange={e => setKeepalive(parseInt(e.target.value))} className="w-full"/>
        </div>

        <div className="mb-6 border-t border-gray-600 pt-4">
          <h3 className="font-semibold mb-3">Entry/Exit Counting</h3>
          <div className="flex flex-col gap-2 mb-4 text-sm">
            <label className="flex items-center gap-2">
              <input type="radio" name="countingMode" checked={countingMode === "Frame-Based (Whole Frame)"} onChange={() => setCountingMode("Frame-Based (Whole Frame)")} />
              Frame-Based (Whole Frame)
            </label>
            <label className="flex items-center gap-2">
              <input type="radio" name="countingMode" checked={countingMode === "Line-Based (Virtual Line)"} onChange={() => setCountingMode("Line-Based (Virtual Line)")} />
              Line-Based (Virtual Line)
            </label>
          </div>

          {countingMode === "Line-Based (Virtual Line)" ? (
            <>
              <label className="block text-sm mb-1">Line Orientation</label>
              <select value={lineOrientation} onChange={e => setLineOrientation(e.target.value)} className="w-full bg-[#0e1117] border border-gray-600 rounded p-2 mb-4">
                <option>Horizontal</option>
                <option>Vertical</option>
              </select>
              <label className="block text-sm mb-1">Line Position ({linePosition}%)</label>
              <input type="range" min="10" max="90" step="1" value={linePosition} onChange={e => setLinePosition(parseInt(e.target.value))} className="w-full"/>
            </>
          ) : (
            <>
              <label className="block text-sm mb-1">Max Missing Seconds ({maxMissing})</label>
              <input type="range" min="5" max="120" step="5" value={maxMissing} onChange={e => setMaxMissing(parseInt(e.target.value))} className="w-full"/>
            </>
          )}
        </div>
      </div>

      {/* Main Content */}
      <div className="flex-1 overflow-y-auto p-8">
        <h1 className="text-3xl font-bold mb-2">Real-Time Object Detection Web App</h1>
        <p className="text-gray-400 mb-8">Upload a video and detect objects frame by frame using YOLOv8.</p>

        {errorMsg && (
          <div className="bg-red-900 border border-red-500 text-white px-4 py-3 rounded mb-6">
            <span className="block sm:inline">{errorMsg}</span>
          </div>
        )}

        {!processing && !imageSrc && (
          <div className="border-2 border-dashed border-gray-600 rounded-lg p-10 flex flex-col items-center justify-center mb-6 bg-secondary bg-opacity-50">
            <Upload className="w-12 h-12 text-gray-400 mb-4" />
            <p className="mb-4">Drag and drop video file here</p>
            <input type="file" accept="video/mp4,video/quicktime,video/x-msvideo" onChange={handleFileChange} className="mb-4 text-sm" />
            {file && (
              <button onClick={startProcessing} className="bg-primary hover:bg-red-600 text-white font-semibold py-2 px-6 rounded inline-flex items-center gap-2 transition-colors">
                <Play className="w-4 h-4" /> Start Processing
              </button>
            )}
          </div>
        )}

        {processing && !imageSrc && (
          <div className="border-2 border-dashed border-gray-600 rounded-lg p-10 flex flex-col items-center justify-center mb-6 bg-secondary bg-opacity-50 text-gray-400">
            <RefreshCw className="w-10 h-10 animate-spin mb-4 text-primary" />
            <p className="text-lg">Uploading and Starting Model...</p>
            <p className="text-sm mt-2">This may take a few seconds.</p>
          </div>
        )}

        {imageSrc && (
          <div className="mb-6">
            <div className="flex justify-between items-center mb-4">
              <h3 className="text-xl font-semibold flex items-center gap-2">
                {processing ? (
                  <><RefreshCw className="w-5 h-5 animate-spin" /> Processing Video...</>
                ) : (
                  <>Processing Complete!</>
                )}
              </h3>
              
              <button 
                onClick={resetUpload} 
                className={`${processing ? 'bg-red-700 hover:bg-red-600' : 'bg-gray-700 hover:bg-gray-600'} text-white font-semibold py-2 px-4 rounded inline-flex items-center gap-2 transition-colors`}
              >
                {processing ? (
                  <><Plus className="w-4 h-4" /> Stop & Upload New</>
                ) : (
                  <><Plus className="w-4 h-4" /> Upload Another Video</>
                )}
              </button>
            </div>
            
            <div className="grid grid-cols-2 md:grid-cols-6 gap-4 mb-4">
              <MetricCard label="Video Second" value={metrics.video_second} />
              <MetricCard label="Objects in Frame" value={metrics.objects_in_frame} />
              <MetricCard label="Processing FPS" value={metrics.fps} />
              <MetricCard label="Total Unique" value={metrics.total_unique} />
              <MetricCard label="Total Entered" value={metrics.total_entered} />
              <MetricCard label="Total Exited" value={metrics.total_exited} />
            </div>
            
            <div className="w-full bg-black rounded-lg overflow-hidden border border-gray-700 shadow-xl mb-4 flex flex-col relative">
              <img src={imageSrc} alt="Processed Frame" className="max-h-[600px] object-contain w-full" />
              {processing && (
                <div className="absolute top-2 right-2 bg-black bg-opacity-75 text-xs px-2 py-1 rounded text-red-500 font-bold animate-pulse flex items-center gap-1">
                  <div className="w-2 h-2 bg-red-500 rounded-full"></div> LIVE
                </div>
              )}
              
              {/* Progress Bar Container */}
              <div className="w-full bg-secondary p-3 border-t border-gray-700">
                <div className="flex justify-between text-xs text-gray-400 mb-1 font-semibold tracking-wider uppercase">
                  <span>Current: {metrics.video_second}s</span>
                  <span>Total: {metrics.total_seconds || 0}s</span>
                </div>
                <div className="w-full bg-gray-800 h-2 rounded-full overflow-hidden">
                  <div 
                    className="bg-primary h-full transition-all duration-300 ease-linear" 
                    style={{ width: `${metrics.total_seconds > 0 ? Math.min((metrics.video_second / metrics.total_seconds) * 100, 100) : 0}%` }}
                  ></div>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-4">
              <MetricCard label="Motion Score" value={metrics.motion_score} />
              <MetricCard label="Frames Skipped" value={metrics.frames_skipped} />
              <MetricCard label="Frames Processed" value={metrics.frames_processed} />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
