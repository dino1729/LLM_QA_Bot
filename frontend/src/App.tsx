import { useState } from 'react';
import { DocumentQA } from './components/DocumentQA';
import { AIAssistant } from './components/AIAssistant';
import { FunTools } from './components/FunTools';
import { ImageStudio } from './components/ImageStudio';
import { MemoryPalace } from './components/MemoryPalace';
import { MemoryWikiAtlas } from './components/MemoryWikiAtlas';

const tools = [
  {
    id: 'docqa',
    label: 'Document Q&A',
    shortLabel: 'Doc Q&A',
    tagline: 'Summarize a video, article, file, or media link, then ask about it.',
    Screen: DocumentQA,
  },
  {
    id: 'ai',
    label: 'AI Assistant',
    shortLabel: 'Assistant',
    tagline: 'Ask anything. Answers draw on a live web search.',
    Screen: AIAssistant,
  },
  {
    id: 'memory',
    label: 'Memory Palace',
    shortLabel: 'Memory',
    tagline: 'Search and question everything you have saved.',
    Screen: MemoryPalace,
  },
  {
    id: 'fun',
    label: 'Fun Tools',
    shortLabel: 'Tools',
    tagline: 'Plan a trip or settle what to eat.',
    Screen: FunTools,
  },
  {
    id: 'image',
    label: 'Image Studio',
    shortLabel: 'Image',
    tagline: 'Generate a new image or restyle one of yours.',
    Screen: ImageStudio,
  },
] as const;

function App() {
  const [activeTool, setActiveTool] = useState<(typeof tools)[number]>(tools[0]);

  if (window.location.pathname.startsWith('/wiki')) {
    return <MemoryWikiAtlas />;
  }

  return (
    <>
      <header className="site-header">
        <div className="site-header-inner">
          <a className="wordmark" href="/" aria-label="Nexus Mind home">Nexus Mind</a>

          <nav className="tabs" aria-label="Tools">
            {tools.map(tool => (
              <button
                key={tool.id}
                type="button"
                className="tab-btn"
                aria-label={tool.label}
                aria-pressed={activeTool === tool}
                onClick={() => {
                  if (tool !== activeTool) {
                    setActiveTool(tool);
                    window.scrollTo(0, 0);
                  }
                }}
              >
                <span className="tab-label-short">{tool.shortLabel}</span>
                <span className="tab-label-full">{tool.label}</span>
              </button>
            ))}
          </nav>

          <a className="header-link" href="/wiki">Wiki</a>
        </div>
      </header>

      <div className="container">
        <section className="tool-hero">
          <h1>{activeTool.label}</h1>
          <p>{activeTool.tagline}</p>
        </section>

        <main>
          <activeTool.Screen />
        </main>
      </div>
    </>
  );
}

export default App;
