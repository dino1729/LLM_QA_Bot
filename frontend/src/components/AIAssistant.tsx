import { useState, useEffect, useRef } from 'react';
import { api, isAbortError, type InternetSource } from '../api';
import { ChatTranscript } from './ChatTranscript';

function formatProgress(statuses: string[], sources: InternetSource[]) {
  const lines = ['Quick search in progress'];
  statuses.forEach(status => lines.push(`- ${status}`));

  if (sources.length > 0) {
    lines.push('', 'Sources found:');
    sources.forEach((source, index) => {
      lines.push(`${index + 1}. ${source.title || source.url || 'Untitled source'}`);
      if (source.url) lines.push(`   ${source.url}`);
      if (source.snippet) lines.push(`   ${source.snippet.slice(0, 180)}`);
    });
  }

  return lines.join('\n');
}

export function AIAssistant() {
  const [provider, setProvider] = useState('litellm');
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [model, setModel] = useState('');
  const [maxTokens, setMaxTokens] = useState(4096);
  const [temperature, setTemperature] = useState(0.5);
  const [loadingModels, setLoadingModels] = useState(false);
  
  const [history, setHistory] = useState<string[][]>([]);
  const [message, setMessage] = useState('');
  const [loading, setLoading] = useState(false);
  const activeChatCancelRef = useRef<(() => void) | null>(null);
  const chatRequestIdRef = useRef(0);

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
      activeChatCancelRef.current?.();
    };
  }, []);

  const handleProviderChange = (newProvider: string) => {
    setProvider(newProvider);
    setModel(''); // Reset model when provider changes
  };

  const handleSend = async () => {
    if (!message.trim() || !model) return;
    const userMessage = message; // Capture message before clearing
    const requestId = chatRequestIdRef.current + 1;
    chatRequestIdRef.current = requestId;
    setHistory(prev => [...prev, [userMessage, 'Quick search in progress']]);
    setMessage('');
    setLoading(true);
    const progressStatuses: string[] = [];
    let progressSources: InternetSource[] = [];
    
    try {
      // Format model name as PROVIDER:model_name for backend
      const modelName = `${provider.toUpperCase()}:${model}`;
      const updateAssistantMessage = (content: string) => {
        setHistory(prev => {
          const updated = [...prev];
          updated[updated.length - 1] = [userMessage, content];
          return updated;
        });
      };
      const chatCall = api.chat.internetStream(
        userMessage,
        history,
        modelName,
        maxTokens,
        temperature,
        event => {
          if (chatRequestIdRef.current !== requestId) return;
          if (event.type === 'status') {
            progressStatuses.push(event.message);
            updateAssistantMessage(formatProgress(progressStatuses, progressSources));
          } else if (event.type === 'sources') {
            progressSources = event.sources || [];
            updateAssistantMessage(formatProgress(progressStatuses, progressSources));
          } else if (event.type === 'final') {
            updateAssistantMessage(event.response);
          } else if (event.type === 'error') {
            updateAssistantMessage(`Error: ${event.message}`);
          }
        }
      );
      activeChatCancelRef.current = chatCall.cancel;
      await chatCall.promise;
    } catch (e) {
      // Ignore abort errors (request cancelled)
      if (isAbortError(e)) {
        if (chatRequestIdRef.current !== requestId) return;
        const statusMessage = e.timeout
          ? 'Timed out while researching. Please try again with a narrower question.'
          : 'Stopped.';
        setHistory(prev => [...prev.slice(0, -1), [userMessage, statusMessage]]);
        return;
      }
      if (chatRequestIdRef.current !== requestId) return;
      // Replace placeholder with error message using functional update
      setHistory(prev => [...prev.slice(0, -1), [userMessage, 'Error: ' + e]]);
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
    setLoading(false);
  };

  const exampleQueries = [
    "What's the latest news about AI?",
    "Research quantum computing breakthroughs",
    "What's the weather in San Francisco?"
  ];

  return (
    <div className="ai-assistant">
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">AI Assistant</h2>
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
        
        <details className="response-settings">
          <summary>Response settings</summary>
          <div className="response-settings-fields">
            <label>
              Max tokens: <strong>{maxTokens}</strong>
              <input
                type="range"
                min="100"
                max="8000"
                step="100"
                value={maxTokens}
                onChange={e => setMaxTokens(Number(e.target.value))}
              />
            </label>
            <label>
              Temperature: <strong>{temperature.toFixed(1)}</strong>
              <input
                type="range"
                min="0"
                max="1"
                step="0.1"
                value={temperature}
                onChange={e => setTemperature(Number(e.target.value))}
              />
            </label>
          </div>
        </details>

        {history.length > 0 && <ChatTranscript messages={history} plainText />}

        <form className="chat-controls" onSubmit={event => {
          event.preventDefault();
          void handleSend();
        }}>
          <input
            type="text"
            aria-label="Message"
            enterKeyHint="send"
            placeholder="Ask anything…"
            value={message}
            onChange={e => setMessage(e.target.value)}
            disabled={loading}
          />
          {loading ? (
            <button className="btn btn-secondary" type="button" onClick={handleStop}>Stop</button>
          ) : (
            <button className="btn btn-primary" type="submit" disabled={!model || !message.trim()}>Send</button>
          )}
        </form>
        {(history.length > 0 || message) && (
          <button className="chat-clear" type="button" onClick={handleRefreshChat}>Clear chat</button>
        )}
        {history.length === 0 && (
          <div className="example-prompts">
            {exampleQueries.map(query => (
              <button key={query} type="button" className="btn btn-secondary" onClick={() => setMessage(query)}>
                {query}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
