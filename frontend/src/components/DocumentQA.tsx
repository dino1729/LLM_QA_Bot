import { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import { api, isAbortError, isTimeoutError, type AnalyzeResponse, type CancellableApiCall } from '../api';
import { ChatTranscript } from './ChatTranscript';

export function DocumentQA() {
  const [subTab, setSubTab] = useState('video');
  const [provider, setProvider] = useState('litellm');
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [model, setModel] = useState('');
  const [loadingModels, setLoadingModels] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  
  // Inputs
  const [url, setUrl] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [memorize, setMemorize] = useState(false);
  
  // Chat
  const [chatHistory, setChatHistory] = useState<string[][]>([]);
  const [message, setMessage] = useState('');
  const [answering, setAnswering] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [notification, setNotification] = useState<{message: string, type: 'success' | 'error'} | null>(null);
  const activeAskCancelRef = useRef<(() => void) | null>(null);
  const askRequestIdRef = useRef(0);

  const showNotification = (message: string, type: 'success' | 'error' = 'success') => {
    setNotification({ message, type });
    setTimeout(() => setNotification(null), type === 'error' ? 6000 : 3000);
  };

  // Fetch models when provider changes
  useEffect(() => {
    let cancelled = false;
    let cancelFn: (() => void) | null = null;
    
    const fetchModels = async () => {
      setLoadingModels(true);
      const apiCall = api.models.list(provider);
      cancelFn = apiCall.cancel;
      
      try {
        const response = await apiCall.promise;
        if (!cancelled) {
          setAvailableModels(response.models || []);
          // Set first model as default
          if (response.models && response.models.length > 0) {
            setModel(response.models[0]);
          }
        }
      } catch (error) {
        // Ignore abort errors (component unmounted or request cancelled)
        if (isAbortError(error)) {
          return;
        }
        if (!cancelled) {
          console.error('Error fetching models:', error);
          setAvailableModels([]);
        }
      } finally {
        if (!cancelled) {
          setLoadingModels(false);
        }
        cancelFn = null;
      }
    };
    
    fetchModels();
    
    return () => {
      cancelled = true;
      if (cancelFn) {
        cancelFn();
      }
    };
  }, [provider]);

  useEffect(() => {
    return () => {
      activeAskCancelRef.current?.();
    };
  }, []);

  const handleProviderChange = (newProvider: string) => {
    setProvider(newProvider);
    setModel(''); // Reset model when provider changes
  };

  const handleProcess = async () => {
    if (!model) return;
    
    // Validate URL for video, article, and media tabs
    if ((subTab === 'video' || subTab === 'article' || subTab === 'media') && (!url || !url.trim())) {
      alert(`Please enter a valid ${subTab} URL`);
      return;
    }
    
    setLoading(true);
    setResult(null);

    try {
      // Format model name as PROVIDER:model_name for backend
      const modelName = `${provider.toUpperCase()}:${model}`;
      let apiCall: CancellableApiCall<AnalyzeResponse> | null = null;
      if (subTab === 'video') {
        apiCall = api.analyze.youtube(url, memorize, modelName);
      } else if (subTab === 'article') {
        apiCall = api.analyze.article(url, memorize, modelName);
      } else if (subTab === 'media') {
        apiCall = api.analyze.media(url, memorize, modelName);
      } else if (subTab === 'file' && file) {
        const fd = new FormData();
        fd.append('files', file);
        fd.append('memorize', memorize.toString());
        fd.append('model_name', modelName);
        apiCall = api.analyze.file(fd);
      } else {
        return;
      }

      const res = await apiCall.promise;
      setResult(res);
    } catch (e) {
      if (isTimeoutError(e)) {
        showNotification('Processing timed out. Long videos or media can take a while; try a shorter source.', 'error');
        return;
      }
      // Ignore user-initiated cancellations
      if (isAbortError(e)) {
        return;
      }
      console.error(e);
      showNotification('Error processing: ' + (e instanceof Error ? e.message : String(e)), 'error');
    } finally {
      setLoading(false);
    }
  };

  const handleAsk = async () => {
    if (!message.trim() || !model) return;
    const userMessage = message;
    const requestId = askRequestIdRef.current + 1;
    askRequestIdRef.current = requestId;
    const newHistory = [...chatHistory, [userMessage, '']];
    setChatHistory(newHistory);
    setMessage('');
    setAnswering(true);
    let currentAnswer = '';
    
    try {
      // Format model name as PROVIDER:model_name for backend
      const modelName = `${provider.toUpperCase()}:${model}`;
      
      // Pass newHistory (with current message) instead of stale chatHistory
      const askCall = api.docqa.askStream(userMessage, newHistory, modelName, (chunk) => {
        if (askRequestIdRef.current !== requestId) return;
        currentAnswer += chunk;
        setChatHistory(prev => {
          const updated = [...prev];
          updated[updated.length - 1] = [userMessage, currentAnswer];
          return updated;
        });
      });
      activeAskCancelRef.current = askCall.cancel;
      
      await askCall.promise;
    } catch (e) {
      // Ignore abort errors (request cancelled)
      if (isAbortError(e)) {
        if (askRequestIdRef.current !== requestId) return;
        setChatHistory(prev => {
          const updated = [...prev];
          updated[updated.length - 1] = [userMessage, currentAnswer || 'Stopped.'];
          return updated;
        });
        return;
      }
      if (askRequestIdRef.current !== requestId) return;
      setChatHistory(prev => {
        const updated = [...prev];
        updated[updated.length - 1] = [userMessage, 'Error: ' + (e instanceof Error ? e.message : String(e))];
        return updated;
      });
    } finally {
      if (askRequestIdRef.current === requestId) {
        activeAskCancelRef.current = null;
        setAnswering(false);
      }
    }
  };

  const handleStopAsk = () => {
    activeAskCancelRef.current?.();
  };

  const handleRefreshChat = () => {
    askRequestIdRef.current += 1;
    activeAskCancelRef.current?.();
    activeAskCancelRef.current = null;
    setChatHistory([]);
    setMessage('');
    setAnswering(false);
  };

  return (
    <div className="doc-qa">
      {notification && (
        <div className={`notification${notification.type === 'error' ? ' is-error' : ''}`} role="status">
          {notification.message}
        </div>
      )}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">Source</h2>
          <div className="model-controls">
            <select aria-label="Provider" value={provider} onChange={e => handleProviderChange(e.target.value)}>
              <option value="litellm">LiteLLM</option>
              <option value="ollama">Ollama</option>
            </select>
            <select
              aria-label="Model"
              value={model}
              onChange={e => setModel(e.target.value)}
              disabled={loadingModels || availableModels.length === 0}
            >
              {loadingModels ? (
                <option value="">Loading models...</option>
              ) : availableModels.length === 0 ? (
                <option value="">No models available</option>
              ) : (
                availableModels.map(m => (
                  <option key={m} value={m}>{m}</option>
                ))
              )}
            </select>
          </div>
        </div>
        
        <div className="field">
          <div className="pill-tabs">
            {['video', 'article', 'file', 'media'].map(t => (
              <button
                key={t}
                className={`pill-btn ${subTab === t ? 'active' : ''}`}
                aria-pressed={subTab === t}
                onClick={() => setSubTab(t)}
              >
                {t.charAt(0).toUpperCase() + t.slice(1)}
              </button>
            ))}
          </div>
        </div>

        <div className="analysis-controls">
          {subTab === 'file' ? (
            <label className="analysis-source upload-control">
              <span>{file ? file.name : 'Choose file'}</span>
              <input
                className="visually-hidden"
                type="file"
                aria-label="Choose document"
                onChange={e => setFile(e.target.files?.[0] || null)}
              />
            </label>
          ) : (
            <input
              className="analysis-source"
              type="text"
              inputMode="url"
              aria-label={`${subTab} URL`}
              placeholder={`Enter ${subTab} URL...`}
              value={url}
              onChange={e => setUrl(e.target.value)}
            />
          )}
          
          <label className="check-control">
            <input
              type="checkbox"
              checked={memorize}
              onChange={e => setMemorize(e.target.checked)}
            />
            <span>Memorize</span>
          </label>

          <button className="btn btn-primary" onClick={handleProcess} disabled={loading}>
            {loading ? (
              <>
                <div className="loader"></div>
                <span>Processing</span>
              </>
            ) : 'Process'}
          </button>
        </div>
        
        {result && (
          <div className="result-panel">
            <h3 className="result-title">
              {result.video_title || result.article_title || result.file_title || result.media_title || 'Analysis Result'}
            </h3>
            <p className="result-meta">{result.message}</p>
            {[
              result.video_memoryupload_status,
              result.article_memoryupload_status,
              result.media_memoryupload_status,
              result.file_memoryupload_status,
            ].filter((status): status is string => Boolean(status)).map(status => (
              <p key={status} className={`result-status${status.includes('failed') ? ' is-failed' : ''}`}>
                {status}
              </p>
            ))}
            <details open>
              <summary className="result-summary-toggle">Key takeaways</summary>
              <div className="prose result-summary">
                <ReactMarkdown>{result.summary ?? 'No summary available'}</ReactMarkdown>
              </div>
            </details>
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <h2 className="card-title">Ask Questions</h2>
          <div className="card-actions">
            <button
              className="btn btn-secondary"
              type="button"
              onClick={handleRefreshChat}
              disabled={chatHistory.length === 0 && !message && !answering}
            >
              Refresh Chat
            </button>
            <button
              className="btn btn-secondary"
              disabled={resetting}
              onClick={async () => {
                setResetting(true);
                try {
                  await api.docqa.reset().promise;
                  handleRefreshChat();
                  showNotification('Database reset successfully!');
                } catch (e) {
                  if (isAbortError(e)) return;
                  showNotification('Error resetting database: ' + (e instanceof Error ? e.message : String(e)), 'error');
                } finally {
                  setResetting(false);
                }
              }}
            >
              {resetting ? (
                <>
                  <div className="loader loader-sm"></div>
                  <span>Resetting…</span>
                </>
              ) : 'Reset DB'}
            </button>
          </div>
        </div>
        
        <ChatTranscript messages={chatHistory}>
          <p className="empty-state">Process a video, article, file, or media URL above, then ask questions about it here.</p>
        </ChatTranscript>

        <form className="chat-controls" onSubmit={event => {
          event.preventDefault();
          void handleAsk();
        }}>
          <input
            type="text"
            aria-label="Question about the document"
            enterKeyHint="send"
            placeholder="Ask a question…"
            value={message}
            onChange={e => setMessage(e.target.value)}
            disabled={answering}
          />
          {answering ? (
            <button className="btn btn-secondary" type="button" onClick={handleStopAsk}>Stop</button>
          ) : (
            <button className="btn btn-primary" type="submit" disabled={!model || !result || !message.trim()}>Send</button>
          )}
        </form>
      </div>
    </div>
  );
}
