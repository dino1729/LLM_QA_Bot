import { useState } from 'react';
import { api, isAbortError, isTimeoutError } from '../api';

interface ApiErrorShape {
  response?: {
    data?: {
      error?: string;
      message?: string;
    };
  };
  message?: string;
}

const TIMEOUT_MESSAGE = 'The image service took too long to respond. Please try again.';

export function ImageStudio() {
  const [mode, setMode] = useState('generate'); // generate | edit
  const [prompt, setPrompt] = useState('A futuristic cityscape at sunset, synthwave style');
  const [enhancedPrompt, setEnhancedPrompt] = useState('');
  const [size, setSize] = useState('1024x1024');
  const [provider, setProvider] = useState('nvidia');
  const [imgUrl, setImgUrl] = useState('');
  const [loading, setLoading] = useState(false);
  const [enhancing, setEnhancing] = useState(false);
  const [surprising, setSurprising] = useState(false);
  const [uploading, setUploading] = useState(false);
  
  /**
   * Extract a readable error message from various error types.
   * Handles Error objects, API response errors, and unknown error types.
   */
  const getErrorMessage = (e: unknown): string => {
    if (typeof e === 'string') return e;
    if (e instanceof Error) return e.message;
    if (e && typeof e === 'object') {
      const errorObj = e as ApiErrorShape;
      // Try multiple paths to extract error info
      return errorObj.response?.data?.error || 
             errorObj.response?.data?.message ||
             errorObj.message || 
             JSON.stringify(e);
    }
    return String(e);
  };
  
  // Edit mode
  const [editFile, setEditFile] = useState<File | null>(null);
  const [editFileUrl, setEditFileUrl] = useState('');

  const presetPrompts = [
    { label: 'Cityscape', text: 'A futuristic cityscape at sunset, synthwave style' },
    { label: 'Space dog', text: 'A golden retriever wearing a space helmet, digital art' },
    { label: 'Giant burger', text: 'A giant cheeseburger resting on a mountaintop' },
    { label: 'Watercolor', text: 'A dense forest painted in watercolor style' }
  ];

  const editPresets = [
    { label: 'Studio Ghibli', text: 'Convert to Studio Ghibli animation style' },
    { label: 'The Simpsons', text: 'Turn the subjects into Simpsons characters' },
    { label: 'South Park', text: 'Turn the subjects into South Park characters' },
    { label: 'Comic book', text: 'Convert to comic book style with dramatic effects' }
  ];

  const handleGenerate = async () => {
    setLoading(true);
    try {
      const { promise } = api.image.generate(prompt, enhancedPrompt, size, provider);
      const res = await promise;
      setImgUrl(`/api/files/${res.image_path}`);
    } catch (e) {
      // Timeouts get a message; user cancellations are ignored
      if (isTimeoutError(e)) {
        alert(TIMEOUT_MESSAGE);
        return;
      }
      if (isAbortError(e)) {
        return;
      }
      console.error('Error generating image:', e);
      alert('Error generating image: ' + getErrorMessage(e));
    } finally {
      setLoading(false);
    }
  };

  const handleEnhance = async () => {
    setEnhancing(true);
    try {
      const { promise } = api.image.enhance(prompt, provider);
      const res = await promise;
      setEnhancedPrompt(res.enhanced_prompt);
    } catch (e) {
      // Timeouts get a message; user cancellations are ignored
      if (isTimeoutError(e)) {
        alert(TIMEOUT_MESSAGE);
        return;
      }
      if (isAbortError(e)) {
        return;
      }
      console.error('Error enhancing prompt:', e);
      alert('Error enhancing prompt: ' + getErrorMessage(e));
    } finally {
      setEnhancing(false);
    }
  };

  const handleSurprise = async () => {
    setSurprising(true);
    try {
      const { promise } = api.image.surprise(provider);
      const res = await promise;
      setPrompt(res.prompt);
      setEnhancedPrompt('');
    } catch (e) {
      // Timeouts get a message; user cancellations are ignored
      if (isTimeoutError(e)) {
        alert(TIMEOUT_MESSAGE);
        return;
      }
      if (isAbortError(e)) {
        return;
      }
      console.error('Error getting surprise prompt:', e);
      alert('Error getting surprise prompt: ' + getErrorMessage(e));
    } finally {
      setSurprising(false);
    }
  };
  
  const handleUpload = async (file: File) => {
      setUploading(true);
      try {
        const { promise } = api.image.upload(file);
        const res = await promise;
        // Only update state after successful upload
        setEditFile(file);
        setEditFileUrl(res.file_path);
      } catch (e) {
        // Timeouts get a message; user cancellations are ignored
        if (isTimeoutError(e)) {
          alert(TIMEOUT_MESSAGE);
          return;
        }
        if (isAbortError(e)) {
          return;
        }
        // Surface error to user and reset state to prevent inconsistency
        console.error('Error uploading file:', e);
        alert('Error uploading file: ' + getErrorMessage(e));
        setEditFile(null);
        setEditFileUrl('');
      } finally {
        setUploading(false);
      }
  }

  const handleEdit = async () => {
      if (!editFileUrl) return alert("Upload an image first");
      setLoading(true);
      try {
          const { promise } = api.image.edit(editFileUrl, prompt, enhancedPrompt, size, provider);
          const res = await promise;
          setImgUrl(`/api/files/${res.image_path}`);
      } catch(e) {
          // Timeouts get a message; user cancellations are ignored
          if (isTimeoutError(e)) {
            alert(TIMEOUT_MESSAGE);
            return;
          }
          if (isAbortError(e)) {
            return;
          }
          console.error('Error editing image:', e);
          alert('Error editing image: ' + getErrorMessage(e)); 
      }
      finally { 
          setLoading(false); 
      }
  }

  return (
    <div className="image-studio">
      <div className="section-tabs">
        <div className="pill-tabs">
          <button className={`pill-btn ${mode === 'generate' ? 'active' : ''}`} aria-pressed={mode === 'generate'} onClick={() => setMode('generate')}>
            Generate
          </button>
          <button className={`pill-btn ${mode === 'edit' ? 'active' : ''}`} aria-pressed={mode === 'edit'} onClick={() => setMode('edit')}>
            Edit
          </button>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h2 className="card-title">{mode === 'generate' ? 'Generate an image' : 'Edit an image'}</h2>
          <select className="image-provider" aria-label="Image provider" value={provider} onChange={e => setProvider(e.target.value)}>
            <option value="nvidia">NVIDIA (Stable Diffusion 3)</option>
          </select>
        </div>

        {mode === 'edit' && (
          <div className="field">
            <span className="field-label">Image to edit</span>
            <label className={`upload-control dropzone${editFile ? ' is-filled' : ''}${uploading ? ' is-busy' : ''}`}>
              {uploading ? (
                <>
                  <p className="dropzone-title">Uploading…</p>
                  <p className="dropzone-hint">Please wait</p>
                </>
              ) : editFile ? (
                <>
                  <p className="dropzone-title">{editFile.name}</p>
                  <p className="dropzone-hint">Choose a different image</p>
                </>
              ) : (
                <>
                  <p className="dropzone-title">Choose an image</p>
                  <p className="dropzone-hint">PNG, JPG, or WEBP up to 10MB</p>
                </>
              )}
              <input
                className="visually-hidden"
                type="file"
                aria-label="Upload image to edit"
                onChange={e => e.target.files && handleUpload(e.target.files[0])}
                accept="image/*"
                disabled={uploading}
              />
            </label>
          </div>
        )}

        <div className="field">
          <label className="field-label" htmlFor="image-prompt">Prompt</label>
          <textarea
            id="image-prompt"
            value={prompt}
            onChange={e => setPrompt(e.target.value)}
            rows={3}
            placeholder="Describe the image you want to create…"
          />
        </div>

        <div className="image-actions">
          <select aria-label="Image size" value={size} onChange={e => setSize(e.target.value)}>
            <option value="1024x1024">1024×1024 (Square)</option>
            <option value="1024x1536">1024×1536 (Portrait)</option>
            <option value="1536x1024">1536×1024 (Landscape)</option>
          </select>
          <button className="btn btn-secondary" onClick={handleEnhance} disabled={enhancing}>
            {enhancing ? 'Enhancing…' : 'Enhance prompt'}
          </button>
          <button className="btn btn-secondary" onClick={handleSurprise} disabled={surprising}>
            {surprising ? 'Loading…' : 'Surprise me'}
          </button>
        </div>

        <div className="image-presets" role="group" aria-label="Prompt presets">
          {(mode === 'generate' ? presetPrompts : editPresets).map(preset => (
            <button key={preset.label} type="button" className="btn btn-secondary" onClick={() => setPrompt(preset.text)}>
              {preset.label}
            </button>
          ))}
        </div>

        {enhancedPrompt && (
          <div className="enhanced-prompt">
            <label className="field-label" htmlFor="enhanced-prompt">Enhanced prompt</label>
            <textarea
              id="enhanced-prompt"
              value={enhancedPrompt}
              onChange={e => setEnhancedPrompt(e.target.value)}
              rows={3}
            />
          </div>
        )}

        <button
          className="btn btn-primary btn-cta"
          onClick={mode === 'generate' ? handleGenerate : handleEdit}
          disabled={loading}
        >
          {loading ? (
            <>
              <div className="loader"></div>
              <span>{mode === 'generate' ? 'Generating…' : 'Editing…'}</span>
            </>
          ) : (
            mode === 'generate' ? 'Generate' : 'Apply edit'
          )}
        </button>

        {imgUrl && (
          <div className="image-result">
            <img src={imgUrl} alt="Generated result" />
            <a href={imgUrl} download className="btn btn-secondary btn-cta">
              Download
            </a>
          </div>
        )}
      </div>
    </div>
  );
}
