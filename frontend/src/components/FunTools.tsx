import { useState, useEffect } from 'react';
import { api, isAbortError, isTimeoutError } from '../api';

export function FunTools() {
  const [subTab, setSubTab] = useState('city');
  const [provider, setProvider] = useState('litellm');
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [model, setModel] = useState('');
  const [loadingModels, setLoadingModels] = useState(false);
  
  // City planner
  const [city, setCity] = useState('Tokyo');
  const [days, setDays] = useState(3);
  const [cityResult, setCityResult] = useState('');
  const [cityLoading, setCityLoading] = useState(false);
  const [cityError, setCityError] = useState<string | null>(null);
  
  // Cravings
  const [cravingCity, setCravingCity] = useState('');
  const [craving, setCraving] = useState('');
  const [cravingResult, setCravingResult] = useState('');
  const [cravingLoading, setCravingLoading] = useState(false);
  const [cravingError, setCravingError] = useState<string | null>(null);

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

  const handleProviderChange = (newProvider: string) => {
    setProvider(newProvider);
    setModel(''); // Reset model when provider changes
  };

  const cityExamples = ['Tokyo', 'Paris', 'New York', 'Kyoto', 'Barcelona', 'London'];

  const handleCityPlan = async () => {
    // Validate model is selected
    if (!model) return;
    
    // Validate city input - trim and check if empty
    const trimmedCity = city.trim();
    if (!trimmedCity) {
      setCityError('Please enter a city name');
      return;
    }
    
    // Proceed with API call after validation
    setCityLoading(true);
    setCityResult('');
    setCityError(null); // Clear previous errors
    try {
      // Format model name as PROVIDER:model_name for backend
      const modelName = `${provider.toUpperCase()}:${model}`;
      const { promise } = api.fun.trip(trimmedCity, days.toString(), modelName);
      const res = await promise;
      setCityResult(res.plan);
      setCityError(null); // Clear error on success
    } catch (e) {
      if (isTimeoutError(e)) {
        setCityError('Planning timed out. Try fewer days or a faster model.');
        return;
      }
      // Ignore user-initiated cancellations
      if (isAbortError(e)) {
        return;
      }
      // Set user-friendly error message
      const errorMessage = e instanceof Error ? e.message : String(e);
      setCityError(errorMessage);
    } finally {
      setCityLoading(false);
    }
  };

  const handleCravings = async () => {
    if (!model) return;
    const trimmedCity = cravingCity.trim();
    if (!trimmedCity) {
      setCravingError('Please enter a city name');
      return;
    }
    setCravingLoading(true);
    setCravingResult('');
    setCravingError(null); // Clear previous errors
    try {
      // Format model name as PROVIDER:model_name for backend
      const modelName = `${provider.toUpperCase()}:${model}`;
      const { promise } = api.fun.cravings(trimmedCity, craving, modelName);
      const res = await promise;
      setCravingResult(res.recommendation);
      setCravingError(null); // Clear error on success
    } catch (e) {
      if (isTimeoutError(e)) {
        setCravingError('The recommendation timed out. Please try again or pick a faster model.');
        return;
      }
      // Ignore user-initiated cancellations
      if (isAbortError(e)) {
        return;
      }
      // Set user-friendly error message
      const errorMessage = e instanceof Error ? e.message : String(e);
      setCravingError(errorMessage);
    } finally {
      setCravingLoading(false);
    }
  };

  return (
    <div className="fun-tools">
      <div className="section-tabs">
        <div className="pill-tabs">
          <button className={`pill-btn ${subTab === 'city' ? 'active' : ''}`} aria-pressed={subTab === 'city'} onClick={() => setSubTab('city')}>
            Trip planner
          </button>
          <button className={`pill-btn ${subTab === 'cravings' ? 'active' : ''}`} aria-pressed={subTab === 'cravings'} onClick={() => setSubTab('cravings')}>
            Cravings
          </button>
        </div>
      </div>

      {subTab === 'city' && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Trip planner</h2>
            <div className="model-controls">
              <select
                aria-label="Provider"
                value={provider}
                onChange={e => handleProviderChange(e.target.value)}
              >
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

          <p className="tool-lede">
            A day-by-day itinerary with attractions, food, and the weather forecast for your destination.
          </p>

          <div className="field-grid">
            <div>
              <label className="field-label" htmlFor="trip-city">City</label>
              <input
                id="trip-city"
                type="text"
                value={city}
                onChange={e => {
                  setCity(e.target.value);
                  setCityError(null); // Clear error when input changes
                }}
                placeholder="Tokyo, Paris, New York…"
              />
            </div>
            <div>
              <label className="field-label" htmlFor="trip-days">Days</label>
              <input
                id="trip-days"
                type="number"
                min="1"
                max="10"
                value={days}
                onChange={e => {
                  setDays(parseInt(e.target.value));
                  setCityError(null); // Clear error when input changes
                }}
              />
            </div>
          </div>

          <div className="chip-grid">
            {cityExamples.map(ex => (
              <button
                key={ex}
                onClick={() => {
                  setCity(ex);
                  setCityError(null); // Clear error when selecting example
                }}
                className="btn btn-secondary"
              >
                {ex}
              </button>
            ))}
          </div>

          <button
            className="btn btn-primary btn-cta"
            onClick={handleCityPlan}
            disabled={cityLoading}
          >
            {cityLoading ? (
              <>
                <div className="loader"></div>
                <span>Planning…</span>
              </>
            ) : 'Plan trip'}
          </button>

          {cityError && (
            <div className="alert-error" role="alert">
              <p>{cityError}</p>
            </div>
          )}

          {cityResult && (
            <div className="result-panel">
              <h3 className="result-title">Your {city} itinerary</h3>
              <div className="prose prose-pre">
                {cityResult}
              </div>
            </div>
          )}
        </div>
      )}

      {subTab === 'cravings' && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Cravings</h2>
            <div className="model-controls">
              <select
                aria-label="Provider"
                value={provider}
                onChange={e => handleProviderChange(e.target.value)}
              >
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

          <p className="tool-lede">
            Can't decide what to eat? Describe the mood and get a suggestion.
          </p>

          <div className="field">
            <label className="field-label" htmlFor="craving-city">City</label>
            <input
              id="craving-city"
              type="text"
              value={cravingCity}
              onChange={e => {
                setCravingCity(e.target.value);
                setCravingError(null); // Clear error when input changes
              }}
              placeholder="Tokyo, Paris, New York…"
            />
          </div>

          <div className="field">
            <label className="field-label" htmlFor="craving-text">What are you craving?</label>
            <textarea
              id="craving-text"
              value={craving}
              onChange={e => {
                setCraving(e.target.value);
                setCravingError(null); // Clear error when input changes
              }}
              rows={4}
              placeholder="Cuisine, dietary needs, mood, spice level…"
            />
            <p className="field-hint">
              Try "something spicy and Asian, vegetarian-friendly", or type "idk" to be surprised.
            </p>
          </div>

          <button
            className="btn btn-primary btn-cta"
            onClick={handleCravings}
            disabled={cravingLoading}
          >
            {cravingLoading ? (
              <>
                <div className="loader"></div>
                <span>Thinking…</span>
              </>
            ) : 'Suggest a meal'}
          </button>

          {cravingError && (
            <div className="alert-error" role="alert">
              <p>{cravingError}</p>
            </div>
          )}

          {cravingResult && (
            <div className="result-panel">
              <h3 className="result-title">We recommend</h3>
              <div className="prose prose-pre">
                {cravingResult}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
