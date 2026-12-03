import { useEffect, useMemo, useRef } from 'react';

const AUTO_SCROLL_THRESHOLD_PX = 24;

/**
 * Monitor de consola en tiempo real con desplazamiento interno condicional.
 */
export function LiveTerminal({ logs }) {
  const terminalContainerRef = useRef(null);
  const prevLogsMetaRef = useRef({ length: 0, lastLog: undefined });
  const prevScrollHeightRef = useRef(0);
  const safeLogs = useMemo(() => (Array.isArray(logs) ? logs : []), [logs]);

  useEffect(() => {
    const el = terminalContainerRef.current;
    if (!el) return;

    if (safeLogs.length === 0) {
      prevLogsMetaRef.current = { length: 0, lastLog: undefined };
      prevScrollHeightRef.current = 0;
      return;
    }

    const prevMeta = prevLogsMetaRef.current;
    const lastLog = safeLogs.at(-1);
    const hasNewLogs =
      safeLogs.length > prevMeta.length ||
      (safeLogs.length > 0 && lastLog !== prevMeta.lastLog);

    if (hasNewLogs) {
      const isInitialLoad = prevMeta.length === 0;
      const prevHeight = prevScrollHeightRef.current;
      const distanceFromBottom = prevHeight > 0
        ? prevHeight - el.scrollTop - el.clientHeight
        : el.scrollHeight - el.scrollTop - el.clientHeight;

      if (isInitialLoad || distanceFromBottom <= AUTO_SCROLL_THRESHOLD_PX) {
        el.scrollTop = el.scrollHeight;
      }
    }

    prevLogsMetaRef.current = { length: safeLogs.length, lastLog };
    prevScrollHeightRef.current = el.scrollHeight;
  }, [safeLogs]);

  const handleScroll = () => {
    const el = terminalContainerRef.current;
    if (!el) return;
    prevScrollHeightRef.current = el.scrollHeight;
  };

  return (
    <div className="panel">
      <h3 className="section-title">Monitor de Consola en Vivo</h3>
      <div
        ref={terminalContainerRef}
        className="live-terminal"
        role="log"
        aria-live="polite"
        onScroll={handleScroll}
      >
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
