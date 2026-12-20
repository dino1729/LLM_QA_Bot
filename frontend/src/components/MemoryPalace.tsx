import { useState, useEffect, useRef } from 'react';
import { ChatTranscript } from './ChatTranscript';
import { api, isAbortError, type MemoryMetadata } from '../api';

interface RetrievedMemory {
  content: string;
  score: number;
  metadata: MemoryMetadata;
}

export function MemoryPalace() {
  const [provider, setProvider] = useState('litellm');
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [model, setModel] = useState('');
  const [loadingModels, setLoadingModels] = useState(false);
  
  const [history, setHistory] = useState<string[][]>([]);
  const [message, setMessage] = useState('');
  const [loading, setLoading] = useState(false);
  const [retrievedMemories, setRetrievedMemories] = useState<RetrievedMemory[]>([]);
  const [resetting, setResetting] = useState(false);
  const activeChatCancelRef = useRef<(() => void) | null>(null);
  const chatRequestIdRef = useRef(0);

  // Fetch models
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
          if (response.models && response.models.length > 0) {
            setModel(response.models[0]);
          }
        }
      } catch (error) {
        if (isAbortError(error)) return;
        if (!cancelled) {
          console.error('Error fetching models:', error);
          setAvailableModels([]);
        }
      } finally {
        if (!cancelled) setLoadingModels(false);
        cancelFn = null;
      }
    };
    
    fetchModels();
    
    return () => {
      cancelled = true;
      if (cancelFn) cancelFn();
    };
  }, [provider]);

  useEffect(() => {
    return () => {
      activeChatCancelRef.current?.();
    };
  }, []);

  const handleProviderChange = (newProvider: string) => {
    setProvider(newProvider);
    setModel('');
  };

  const handleSend = async () => {
    if (!message.trim() || !model) return;
    
    const userMessage = message;
    const requestId = chatRequestIdRef.current + 1;
    chatRequestIdRef.current = requestId;
    setHistory(prev => [...prev, [userMessage, 'Searching memories...']]);
    setMessage('');
    setLoading(true);
    setRetrievedMemories([]);
    let currentAnswer = '';
    const cancelFns: Array<() => void> = [];
    const cancelActive = () => cancelFns.forEach(cancel => cancel());
    activeChatCancelRef.current = cancelActive;
    
    try {
      const modelName = `${provider.toUpperCase()}:${model}`;
      
      // 1. Search memories first
      const searchCall = api.memoryPalace.search(userMessage, modelName);
      cancelFns.push(searchCall.cancel);
      const searchRes = await searchCall.promise;
      if (chatRequestIdRef.current !== requestId) return;
      setRetrievedMemories(searchRes.results);
      
      // 2. Stream answer
      setHistory(prev => {
        const updated = [...prev];
        updated[updated.length - 1] = [userMessage, '']; // Clear "Searching..."
        return updated;
      });
      
      const streamCall = api.memoryPalace.askStream(userMessage, history, modelName, (chunk) => {
        if (chatRequestIdRef.current !== requestId) return;
        currentAnswer += chunk;
        setHistory(prev => {
          const updated = [...prev];
          updated[updated.length - 1] = [userMessage, currentAnswer];
          return updated;
        });
      });
      cancelFns.push(streamCall.cancel);
      
      await streamCall.promise;
      
    } catch (e) {
      if (isAbortError(e)) {
        if (chatRequestIdRef.current !== requestId) return;
        setHistory(prev => {
          const updated = [...prev];
          updated[updated.length - 1] = [userMessage, currentAnswer || 'Stopped.'];
          return updated;
        });
        return;
      }
      if (chatRequestIdRef.current !== requestId) return;
      setHistory(prev => {
        const updated = [...prev];
        updated[updated.length - 1] = [userMessage, 'Error: ' + e];
        return updated;
      });
    } finally {
      if (chatRequestIdRef.current === requestId) {
        activeChatCancelRef.current = null;
        setLoading(false);
      }
    }
  };

  const handleStop = () => {
    activeChatCancelRef.current?.();
  };

  const handleRefreshChat = () => {
    chatRequestIdRef.current += 1;
    activeChatCancelRef.current?.();
    activeChatCancelRef.current = null;
    setHistory([]);
    setMessage('');
    setRetrievedMemories([]);
    setLoading(false);
  };

  const handleReset = async () => {
    if (!model || !confirm("Are you sure you want to delete all memories for this model?")) return;
    setResetting(true);
    try {
      const modelName = `${provider.toUpperCase()}:${model}`;
      const res = await api.memoryPalace.reset(modelName).promise;
      alert(res.status);
      setHistory([]);
      setRetrievedMemories([]);
    } catch (e) {
      alert("Error resetting: " + e);
    } finally {
      setResetting(false);
    }
  };

  return (
    <div className="memory-palace">
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">Memory Palace</h2>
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
              {loadingModels ? <option>Loading models…</option> : availableModels.length === 0 ? (
                <option>No models available</option>
              ) : availableModels.map(m => <option key={m} value={m}>{m}</option>)}
            </select>
          </div>
          <div className="card-actions">
            <button
              className="btn btn-secondary"
              onClick={handleRefreshChat}
              disabled={history.length === 0 && !message && retrievedMemories.length === 0 && !loading}
              type="button"
            >
              Refresh Chat
            </button>
            <button 
              className="btn btn-secondary"
              onClick={handleReset}
              disabled={resetting}
            >
              Reset Memory
            </button>
          </div>
        </div>

        <div className="memory-layout">
          <div>
            <ChatTranscript messages={history}>
              <p className="empty-state">Ask questions about your saved memories.</p>
            </ChatTranscript>

            <form className="chat-controls" onSubmit={event => {
              event.preventDefault();
              void handleSend();
            }}>
              <input
                type="text"
                aria-label="Question about your memories"
                enterKeyHint="send"
                placeholder="Search your memories…"
                value={message}
                onChange={e => setMessage(e.target.value)}
                disabled={loading}
              />
              {loading ? (
                <button className="btn btn-secondary" type="button" onClick={handleStop}>Stop</button>
              ) : (
                <button className="btn btn-primary" type="submit" disabled={!model || !message.trim()}>Ask</button>
              )}
            </form>
          </div>

          <aside className="memory-context" aria-label="Retrieved context">
            <h3 style={{ marginTop: 0, fontSize: '16px', color: 'var(--text-secondary)' }}>Retrieved Context</h3>
            {retrievedMemories.length === 0 ? (
              <p style={{ fontSize: '13px', color: 'var(--text-muted)', fontStyle: 'italic' }}>
                Relevant memories will appear here when you ask a question.
              </p>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                {retrievedMemories.map((mem, i) => (
                  <div key={i} style={{ 
                    padding: '12px', 
                    background: 'rgba(255,255,255,0.03)', 
                    borderRadius: '8px',
                    borderLeft: `2px solid var(--accent-gold)`
                  }}>
                    <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '4px', display: 'flex', justifyContent: 'space-between' }}>
                      <span>{mem.metadata?.source_type?.toUpperCase()}</span>
                      <span>Score: {mem.score?.toFixed(2)}</span>
                    </div>
                    <div style={{ fontSize: '12px', color: 'var(--text-primary)', maxHeight: '100px', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                      {mem.content}
                    </div>
                    {mem.metadata?.source_ref && (
                      <div style={{ fontSize: '10px', color: 'var(--text-muted)', marginTop: '4px', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        Source: {mem.metadata.source_ref}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </aside>
        </div>
      </div>
    </div>
  );
}
