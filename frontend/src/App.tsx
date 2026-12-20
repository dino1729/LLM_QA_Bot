import { useState } from 'react';
import { DocumentQA } from './components/DocumentQA';
import { AIAssistant } from './components/AIAssistant';
import { FunTools } from './components/FunTools';
import { ImageStudio } from './components/ImageStudio';
import { MemoryPalace } from './components/MemoryPalace';
import { MemoryWikiAtlas } from './components/MemoryWikiAtlas';

const tools = [
  { id: 'docqa', label: 'Document Q&A', shortLabel: 'Doc Q&A', Screen: DocumentQA },
  { id: 'ai', label: 'AI Assistant', shortLabel: 'Assistant', Screen: AIAssistant },
  { id: 'memory', label: 'Memory Palace', shortLabel: 'Memory', Screen: MemoryPalace },
  { id: 'fun', label: 'Fun Tools', shortLabel: 'Tools', Screen: FunTools },
  { id: 'image', label: 'Image Studio', shortLabel: 'Image', Screen: ImageStudio },
] as const;

function App() {
  const [activeTool, setActiveTool] = useState<(typeof tools)[number]>(tools[0]);

  if (window.location.pathname.startsWith('/wiki')) {
    return <MemoryWikiAtlas />;
  }

  return (
    <div className="container">
      <header className="header">
        <h1>Nexus Mind</h1>
      </header>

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

      <main>
        <activeTool.Screen />
      </main>
    </div>
  );
}

export default App;
