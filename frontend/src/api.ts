const API_BASE = '/api';

/**
 * Default timeout for API calls in milliseconds (30 seconds)
 */
const DEFAULT_TIMEOUT = 30000;
/** Image generation/editing, prompt helpers, and trip/cravings planning (3 minutes) */
const LONG_TASK_TIMEOUT = 180000;
/** Document analysis can download and transcribe long media (10 minutes) */
const ANALYZE_TIMEOUT = 600000;

export interface ApiError extends Error {
  status?: number;
  statusText?: string;
  aborted?: boolean;
  timeout?: boolean;
}

export interface MemoryMetadata {
  source_type?: string;
  source_ref?: string;
  [key: string]: unknown;
}

export function isAbortError(error: unknown): error is ApiError {
  return error instanceof Error && Boolean((error as ApiError).aborted);
}

/** True when the request was aborted by its own timeout rather than by the user. */
export function isTimeoutError(error: unknown): error is ApiError {
  return isAbortError(error) && Boolean(error.timeout);
}

/**
 * Extract a readable error message from a non-ok response.
 * Understands FastAPI's {"detail": ...} as well as {"error"} / {"message"} bodies.
 */
async function readErrorMessage(response: Response): Promise<string> {
  const fallback = `API call failed: ${response.status} ${response.statusText}`.trim();
  try {
    const contentType = response.headers.get('content-type');
    if (contentType && contentType.includes('application/json')) {
      const errorData = await response.json();
      const field = errorData?.detail ?? errorData?.error ?? errorData?.message;
      if (typeof field === 'string' && field) return field;
      if (field !== undefined) return JSON.stringify(field);
      return JSON.stringify(errorData);
    }
    const text = await response.text();
    return text || fallback;
  } catch {
    return fallback;
  }
}

async function throwForStatus(response: Response): Promise<void> {
  if (response.ok) return;
  const error = new Error(await readErrorMessage(response)) as ApiError;
  error.status = response.status;
  error.statusText = response.statusText;
  throw error;
}

/**
 * Result type for cancellable API calls - includes both the promise and a cancel function
 */
export interface CancellableApiCall<T> {
  promise: Promise<T>;
  cancel: () => void;
  controller: AbortController;
}

/**
 * Typed helper function for API calls with timeout and cancellation support.
 * Creates an AbortController, sets a default timeout (30s) that aborts the request,
 * passes controller.signal into fetch, clears the timeout in a finally block,
 * and rejects on non-ok responses.
 * 
 * Returns both the promise and a cancel function so callers can cancel on unmount/navigation.
 * 
 * @param url - The API endpoint URL
 * @param options - Optional fetch options (signal will be merged with AbortController signal)
 * @param timeoutMs - Optional timeout in milliseconds (defaults to DEFAULT_TIMEOUT)
 * @returns Object containing promise, cancel function, and AbortController
 */
function apiCall<T>(
  url: string, 
  options?: RequestInit, 
  timeoutMs: number = DEFAULT_TIMEOUT
): CancellableApiCall<T> {
  const controller = new AbortController();
  let timeoutId: ReturnType<typeof setTimeout> | null = null;
  let timedOut = false;
  
  // Merge the provided signal with our controller signal
  // If a signal is provided, abort our controller when that signal aborts
  if (options?.signal) {
    if (options.signal.aborted) {
      controller.abort();
    } else {
      options.signal.addEventListener('abort', () => controller.abort());
    }
  }
  
  const signal = controller.signal;
  
  // Set up timeout that will abort the request
  timeoutId = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  
  const promise = (async (): Promise<T> => {
    try {
      const response = await fetch(url, {
        ...options,
        signal,
      });
      
      // Clear timeout since we got a response
      if (timeoutId !== null) {
        clearTimeout(timeoutId);
        timeoutId = null;
      }
      
      // For non-ok responses, surface the server's error detail
      await throwForStatus(response);
      
      // For successful responses, attempt to parse JSON with error handling
      try {
        const contentType = response.headers.get('content-type');
        if (contentType && contentType.includes('application/json')) {
          return await response.json() as T;
        } else {
          // If response is not JSON, return empty object or throw
          // Some endpoints might return non-JSON (e.g., file downloads)
          // For now, we'll try to parse anyway and let it fail naturally
          return await response.json() as T;
        }
      } catch (parseError) {
        // If JSON parsing fails for successful response, throw descriptive error
        throw new Error(
          `Failed to parse JSON response from ${url}: ${parseError instanceof Error ? parseError.message : 'Unknown error'}`,
          { cause: parseError },
        );
      }
    } catch (error) {
      // Handle abort errors specifically
      if (error instanceof Error && error.name === 'AbortError') {
        const abortError = new Error('Request was cancelled or timed out') as ApiError;
        abortError.aborted = true;
        abortError.timeout = timedOut;
        throw abortError;
      }
      throw error;
    } finally {
      // Always clear timeout in finally block
      if (timeoutId !== null) {
        clearTimeout(timeoutId);
        timeoutId = null;
      }
    }
  })();
  
  return {
    promise,
    cancel: () => {
      controller.abort();
      if (timeoutId !== null) {
        clearTimeout(timeoutId);
        timeoutId = null;
      }
    },
    controller,
  };
}

// Response type definitions

export interface ModelListResponse {
  models: string[];
}

export interface AnalyzeResponse {
  message: string;
  summary: string | null;
  example_queries: string | null;
  video_title?: string | null;
  article_title?: string | null;
  media_title?: string | null;
  file_title?: string | null;
  video_memoryupload_status?: string;
  article_memoryupload_status?: string;
  media_memoryupload_status?: string;
  file_memoryupload_status?: string;
}

export interface DocQAResetResponse {
  status: string;
}

export interface InternetSource {
  title?: string;
  url?: string;
  snippet?: string;
  date?: string;
  source?: string;
}

export type InternetChatEvent =
  | { type: 'status'; message: string }
  | { type: 'sources'; sources: InternetSource[] }
  | { type: 'final'; response: string }
  | { type: 'error'; message: string };

export interface TripResponse {
  plan: string;
}

export interface CravingsResponse {
  recommendation: string;
}

export interface ImageGenerateResponse {
  image_path?: string;
  error?: string;
}

export interface ImageEditResponse {
  image_path?: string;
  error?: string;
}

export interface ImageEnhanceResponse {
  enhanced_prompt: string;
}

export interface ImageSurpriseResponse {
  prompt: string;
}

export interface ImageUploadResponse {
  file_path: string;
}

export interface MemorySearchResponse {
  results: {
    content: string;
    score: number;
    metadata: MemoryMetadata;
  }[];
}

export interface MemoryResetResponse {
  status: string;
}

export interface WikiLink {
  target: string;
  label: string;
  resolved: boolean;
  id: string;
  title: string;
  url: string;
}

export interface WikiPageSummary {
  id: string;
  section: string;
  slug: string;
  url: string;
  title: string;
  type: string;
  summary: string;
  category: string;
  tags: string[];
  sources: string[];
  source_count: number;
  confidence: string;
  last_updated: string;
  path: string;
  quality_flags: string[];
  outgoing_count: number;
  backlink_count: number;
}

export interface WikiPageDetail extends WikiPageSummary {
  body_markdown: string;
  render_markdown: string;
  headings: string[];
  outgoing_links: WikiLink[];
  backlinks: WikiPageSummary[];
}

export interface WikiSummaryResponse {
  vault_path: string;
  vault_exists: boolean;
  wiki_root_exists: boolean;
  total_pages: number;
  sections: Record<string, number>;
  total_source_count: number;
  total_backlinks: number;
  weak_page_count: number;
  categories: Record<string, number>;
  tags: Record<string, number>;
  quality_counts: Record<string, number>;
  message: string;
}

export interface WikiListResponse {
  vault_path: string;
  vault_exists: boolean;
  query: string;
  total: number;
  pages: WikiPageSummary[];
  groups: {
    name: string;
    count: number;
    page_ids: string[];
  }[];
  filters: {
    sections: string[];
    categories: Record<string, number>;
    tags: Record<string, number>;
    quality_flags: Record<string, number>;
  };
  message: string;
}

export const api = {
  models: {
    list: (provider: string): CancellableApiCall<ModelListResponse> => 
      apiCall<ModelListResponse>(`${API_BASE}/models/${provider}`),
  },
  
  analyze: {
    file: (formData: FormData): CancellableApiCall<AnalyzeResponse> => 
      apiCall<AnalyzeResponse>(`${API_BASE}/analyze/file`, {
        method: 'POST',
        body: formData
      }, ANALYZE_TIMEOUT),
    
    youtube: (url: string, memorize: boolean, model: string): CancellableApiCall<AnalyzeResponse> => 
      apiCall<AnalyzeResponse>(`${API_BASE}/analyze/youtube`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, memorize, model_name: model })
      }, ANALYZE_TIMEOUT),
    
    article: (url: string, memorize: boolean, model: string): CancellableApiCall<AnalyzeResponse> => 
      apiCall<AnalyzeResponse>(`${API_BASE}/analyze/article`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, memorize, model_name: model })
      }, ANALYZE_TIMEOUT),
    
    media: (url: string, memorize: boolean, model: string): CancellableApiCall<AnalyzeResponse> => 
      apiCall<AnalyzeResponse>(`${API_BASE}/analyze/media`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, memorize, model_name: model })
      }, ANALYZE_TIMEOUT),
  },
  
  docqa: {
    askStream: (message: string, history: string[][], model: string, onChunk: (chunk: string) => void): CancellableApiCall<void> => {
      const controller = new AbortController();
      const signal = controller.signal;
      
      const promise = (async () => {
        try {
          const response = await fetch(`${API_BASE}/docqa/ask_stream`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message, history, model_name: model }),
            signal
          });

          await throwForStatus(response);
          if (!response.body) throw new Error('No response body');

          const reader = response.body.getReader();
          const decoder = new TextDecoder();

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            const chunk = decoder.decode(value, { stream: true });
            onChunk(chunk);
          }
        } catch (e) {
          if (e instanceof Error && e.name === 'AbortError') {
            const abortError = new Error('Request cancelled') as ApiError;
            abortError.aborted = true;
            throw abortError;
          }
          throw e;
        }
      })();

      return {
        promise,
        cancel: () => controller.abort(),
        controller
      };
    },
    
    reset: (): CancellableApiCall<DocQAResetResponse> => 
      apiCall<DocQAResetResponse>(`${API_BASE}/docqa/reset`, { method: 'POST' }),
  },
  
  chat: {
    internetStream: (
      message: string,
      history: string[][],
      model: string,
      max_tokens: number,
      temperature: number,
      onEvent: (event: InternetChatEvent) => void
    ): CancellableApiCall<void> => {
      const controller = new AbortController();
      const signal = controller.signal;

      const promise = (async () => {
        try {
          const response = await fetch(`${API_BASE}/chat/internet_stream`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message, history, model_name: model, max_tokens, temperature }),
            signal
          });

          await throwForStatus(response);
          if (!response.body) throw new Error('No response body');

          const reader = response.body.getReader();
          const decoder = new TextDecoder();
          let buffer = '';

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';

            for (const line of lines) {
              const trimmed = line.trim();
              if (!trimmed) continue;
              onEvent(JSON.parse(trimmed) as InternetChatEvent);
            }
          }

          const trailing = buffer.trim();
          if (trailing) {
            onEvent(JSON.parse(trailing) as InternetChatEvent);
          }
        } catch (e) {
          if (e instanceof Error && e.name === 'AbortError') {
            const abortError = new Error('Request cancelled') as ApiError;
            abortError.aborted = true;
            throw abortError;
          }
          throw e;
        }
      })();

      return {
        promise,
        cancel: () => controller.abort(),
        controller
      };
    },
  },
  
  fun: {
    trip: (city: string, days: string, model: string): CancellableApiCall<TripResponse> => 
      apiCall<TripResponse>(`${API_BASE}/fun/trip`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ city, days, model_name: model })
      }, LONG_TASK_TIMEOUT),
    
    cravings: (city: string, cuisine: string, model: string): CancellableApiCall<CravingsResponse> => 
      apiCall<CravingsResponse>(`${API_BASE}/fun/cravings`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ city, cuisine, model_name: model })
      }, LONG_TASK_TIMEOUT),
  },
  
  image: {
    generate: (prompt: string, enhanced_prompt: string, size: string, provider: string): CancellableApiCall<ImageGenerateResponse> => 
      apiCall<ImageGenerateResponse>(`${API_BASE}/image/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, enhanced_prompt, size, provider })
      }, LONG_TASK_TIMEOUT),
      
    edit: (img_path: string, prompt: string, enhanced_prompt: string, size: string, provider: string): CancellableApiCall<ImageEditResponse> => 
      apiCall<ImageEditResponse>(`${API_BASE}/image/edit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ img_path, prompt, enhanced_prompt, size, provider })
      }, LONG_TASK_TIMEOUT),
      
    enhance: (prompt: string, provider: string): CancellableApiCall<ImageEnhanceResponse> => 
      apiCall<ImageEnhanceResponse>(`${API_BASE}/image/enhance`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, provider })
      }, LONG_TASK_TIMEOUT),
    
    surprise: (provider: string): CancellableApiCall<ImageSurpriseResponse> => 
      apiCall<ImageSurpriseResponse>(`${API_BASE}/image/surprise`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider })
      }, LONG_TASK_TIMEOUT),
    
    upload: (file: File): CancellableApiCall<ImageUploadResponse> => {
      const fd = new FormData();
      fd.append('file', file);
      return apiCall<ImageUploadResponse>(`${API_BASE}/image/upload`, {
        method: 'POST',
        body: fd
      });
    }
  },

  memoryPalace: {
    search: (query: string, model: string, top_k: number = 5): CancellableApiCall<MemorySearchResponse> => 
      apiCall<MemorySearchResponse>(`${API_BASE}/memory_palace/search`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, model_name: model, top_k })
      }),

    askStream: (message: string, history: string[][], model: string, onChunk: (chunk: string) => void): CancellableApiCall<void> => {
      const controller = new AbortController();
      const signal = controller.signal;
      
      const promise = (async () => {
        try {
          const response = await fetch(`${API_BASE}/memory_palace/ask_stream`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message, history, model_name: model }),
            signal
          });

          await throwForStatus(response);
          if (!response.body) throw new Error('No response body');

          const reader = response.body.getReader();
          const decoder = new TextDecoder();

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            const chunk = decoder.decode(value, { stream: true });
            onChunk(chunk);
          }
        } catch (e) {
          if (e instanceof Error && e.name === 'AbortError') {
            const abortError = new Error('Request cancelled') as ApiError;
            abortError.aborted = true;
            throw abortError;
          }
          throw e;
        }
      })();

      return {
        promise,
        cancel: () => controller.abort(),
        controller
      };
    },

    reset: (model: string): CancellableApiCall<MemoryResetResponse> => 
      apiCall<MemoryResetResponse>(`${API_BASE}/memory_palace/reset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_name: model })
      }),
  },

  wiki: {
    summary: (): CancellableApiCall<WikiSummaryResponse> =>
      apiCall<WikiSummaryResponse>(`${API_BASE}/wiki/summary`),

    pages: (params: {
      query?: string;
      section?: string;
      type?: string;
      category?: string;
      tag?: string;
      quality?: string;
      limit?: number;
    } = {}): CancellableApiCall<WikiListResponse> => {
      const search = new URLSearchParams();
      Object.entries(params).forEach(([key, value]) => {
        if (value !== undefined && value !== null && String(value).trim() !== '') {
          search.set(key, String(value));
        }
      });
      const suffix = search.toString() ? `?${search.toString()}` : '';
      return apiCall<WikiListResponse>(`${API_BASE}/wiki/pages${suffix}`);
    },

    page: (section: string, slug: string): CancellableApiCall<WikiPageDetail> =>
      apiCall<WikiPageDetail>(`${API_BASE}/wiki/pages/${encodeURIComponent(section)}/${encodeURIComponent(slug)}`),
  }
};
