import { useEffect, useMemo, useRef } from 'react';

/**
 * Monitor de consola en tiempo real con desplazamiento interno inteligente.
 */
export function LiveTerminal({ logs }) {
  const terminalContainerRef = useRef(null);
  const safeLogs = useMemo(() => (Array.isArray(logs) ? logs : []), [logs]);

  useEffect(() => {
    if (terminalContainerRef.current) {
      terminalContainerRef.current.scrollTop = terminalContainerRef.current.scrollHeight;
    }
  }, [safeLogs]);

  return (
    <div className="panel">
      <h3 className="section-title">Monitor de Consola en Vivo</h3>
      <div ref={terminalContainerRef} className="live-terminal" role="log" aria-live="polite">
        {safeLogs.length > 0 ? (
          safeLogs.map((log, idx) => (
            <div key={`${idx}-${log.slice(0, 24)}`} className="terminal-line">
              <span className="terminal-prompt">&gt;</span> {log}
            </div>
          ))
        ) : (
          <div className="terminal-empty">
            Sistema listo en espera de comandos de simulación.
          </div>
        )}
      </div>
    </div>
  );
}

export default LiveTerminal;
