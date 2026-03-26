import { useState, useRef } from "react";
import "./App.css";

/**
 * API base URL — in production, change this or use an env variable.
 */
const API_URL = "http://localhost:8000";

function App() {
  // ---- State ----
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [resultImage, setResultImage] = useState(null);
  const [detections, setDetections] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [confidence, setConfidence] = useState(0.25);
  const [dragActive, setDragActive] = useState(false);

  const fileInputRef = useRef(null);

  // ---- Handlers ----

  /** Handle file selection from the file picker. */
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) selectFile(file);
  };

  /** Shared logic for selecting a file (picker or drag-drop). */
  const selectFile = (file) => {
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResultImage(null);
    setDetections([]);
    setError(null);
  };

  /** Drag-and-drop handlers. */
  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(true);
  };
  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
  };
  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      selectFile(e.dataTransfer.files[0]);
    }
  };

  /** Send the image to the backend for inference. */
  const handlePredict = async () => {
    if (!selectedFile) return;

    setLoading(true);
    setError(null);
    setResultImage(null);
    setDetections([]);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch(
        `${API_URL}/predict?confidence=${confidence}`,
        { method: "POST", body: formData }
      );

      if (!response.ok) {
        const errBody = await response.json().catch(() => ({}));
        throw new Error(errBody.detail || `Server error ${response.status}`);
      }

      const data = await response.json();
      setResultImage(`data:image/jpeg;base64,${data.annotated_image}`);
      setDetections(data.detections);
    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  /** Reset the form. */
  const handleClear = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setResultImage(null);
    setDetections([]);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  // ---- Render ----
  return (
    <div className="app">
      {/* ---- Header ---- */}
      <header className="header">
        <div className="header-glow" />
        <h1>
          <span className="icon">🔬</span> Nasal Polyp Detector
        </h1>
        <p className="subtitle">
          Upload a CT scan image to detect nasal polyps using YOLOv8
        </p>
      </header>

      <main className="main">
        {/* ---- Upload Card ---- */}
        <section className="card upload-card">
          <h2>Upload Image</h2>

          {/* Drop zone */}
          <div
            className={`drop-zone ${dragActive ? "drag-active" : ""} ${
              previewUrl ? "has-image" : ""
            }`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
          >
            {previewUrl ? (
              <img
                src={previewUrl}
                alt="Preview"
                className="preview-image"
              />
            ) : (
              <div className="drop-placeholder">
                <span className="drop-icon">📁</span>
                <p>Drag & drop an image here</p>
                <p className="drop-hint">or click to browse</p>
              </div>
            )}
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleFileChange}
              hidden
            />
          </div>

          {/* Confidence slider */}
          <div className="slider-group">
            <label htmlFor="confidence-slider">
              Confidence Threshold:{" "}
              <strong>{confidence.toFixed(2)}</strong>
            </label>
            <input
              id="confidence-slider"
              type="range"
              min="0"
              max="1"
              step="0.01"
              value={confidence}
              onChange={(e) => setConfidence(parseFloat(e.target.value))}
            />
          </div>

          {/* Action buttons */}
          <div className="button-group">
            <button
              className="btn btn-primary"
              onClick={handlePredict}
              disabled={!selectedFile || loading}
            >
              {loading ? (
                <>
                  <span className="spinner" /> Analyzing…
                </>
              ) : (
                "🔍 Detect Polyps"
              )}
            </button>
            <button className="btn btn-secondary" onClick={handleClear}>
              ✕ Clear
            </button>
          </div>
        </section>

        {/* ---- Results Card ---- */}
        <section className="card results-card">
          <h2>Detection Results</h2>

          {/* Error */}
          {error && <div className="error-banner">⚠️ {error}</div>}

          {/* Loading skeleton */}
          {loading && (
            <div className="loading-overlay">
              <div className="pulse-ring" />
              <p>Running inference…</p>
            </div>
          )}

          {/* Annotated image */}
          {resultImage && (
            <div className="result-image-wrapper">
              <img
                src={resultImage}
                alt="Detection result"
                className="result-image"
              />
            </div>
          )}

          {/* Detections list */}
          {detections.length > 0 && (
            <div className="detections-list">
              <h3>
                {detections.length} Detection
                {detections.length !== 1 ? "s" : ""} Found
              </h3>
              <div className="detections-grid">
                {detections.map((d, i) => (
                  <div key={i} className="detection-item">
                    <span className="detection-badge">{d.class_name}</span>
                    <span className="detection-conf">
                      {(d.confidence * 100).toFixed(1)}%
                    </span>
                    <span className="detection-box">
                      ({d.x1.toFixed(0)}, {d.y1.toFixed(0)}) → ({d.x2.toFixed(0)},{" "}
                      {d.y2.toFixed(0)})
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Empty state */}
          {!loading && !resultImage && !error && (
            <div className="empty-state">
              <span className="empty-icon">🩻</span>
              <p>Upload an image and click "Detect Polyps" to see results.</p>
            </div>
          )}
        </section>
      </main>

      <footer className="footer">
        <p>
          Nasal Polyp Detection &middot; YOLOv8 &middot; Built with FastAPI &
          React
        </p>
      </footer>
    </div>
  );
}

export default App;
