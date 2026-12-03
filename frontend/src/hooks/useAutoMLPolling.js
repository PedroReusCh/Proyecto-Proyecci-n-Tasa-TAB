import { useState, useEffect, useRef, useCallback } from 'react';
import { automlService } from '../services/automlService';

const DEFAULT_STATUS_DATA = {
  status: 'idle',
  eda: null,
  automl: null,
  logs: [],
  cache_signature: null,
  exogenous_degraded: false,
  active_horizon: null,
};

const RUNNING_POLL_INTERVAL_MS = 3000;
const IDLE_POLL_INTERVAL_MS = 15000;

function hasSameStatusSnapshot(prev, next) {
  if (!prev || !next) return false;
  const prevLogs = Array.isArray(prev.logs) ? prev.logs : [];
  const nextLogs = Array.isArray(next.logs) ? next.logs : [];
  const prevLastLog = prevLogs.length > 0 ? prevLogs.at(-1) : undefined;
  const nextLastLog = nextLogs.length > 0 ? nextLogs.at(-1) : undefined;

  return (
    prev.status === next.status &&
    (prev.cache_signature ?? null) === (next.cache_signature ?? null) &&
    prevLogs.length === nextLogs.length &&
    prevLastLog === nextLastLog &&
    (prev.active_horizon ?? null) === (next.active_horizon ?? null) &&
    Boolean(prev.exogenous_degraded) === Boolean(next.exogenous_degraded) &&
    Boolean(prev.automl) === Boolean(next.automl) &&
    Boolean(prev.eda) === Boolean(next.eda) &&
    (prev.automl?.winner ?? null) === (next.automl?.winner ?? null) &&
    (prev.eda?.p_value ?? null) === (next.eda?.p_value ?? null)
  );
}

function isCanceledError(err, signal) {
  return Boolean(
    signal?.aborted ||
    err?.code === 'ERR_CANCELED' ||
    err?.name === 'CanceledError' ||
    err?.name === 'AbortError'
  );
}

export function useAutoMLPolling(horizon) {
  const [data, setData] = useState(DEFAULT_STATUS_DATA);
  const [networkError, setNetworkError] = useState(null);

  const timeoutRef = useRef(null);
  const abortControllerRef = useRef(null);
  const requestIdRef = useRef(0);
  const horizonRef = useRef(horizon);
  const isMountedRef = useRef(true);
  const executePollRef = useRef(null);

  const clearScheduledTimer = useCallback(() => {
    if (timeoutRef.current !== null) {
      clearTimeout(timeoutRef.current);
      timeoutRef.current = null;
    }
  }, []);

  const abortInFlightRequest = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  }, []);

  const executePoll = useCallback((targetHorizon) => {
    clearScheduledTimer();
    abortInFlightRequest();

    const controller = new AbortController();
    abortControllerRef.current = controller;
    const currentRequestId = ++requestIdRef.current;

    Promise.resolve(automlService.getStatus(targetHorizon, controller.signal))
      .then((payload) => {
        if (!isMountedRef.current || currentRequestId !== requestIdRef.current || controller.signal.aborted) {
          return;
        }

        const nextData = payload || DEFAULT_STATUS_DATA;
        setData((prev) => (hasSameStatusSnapshot(prev, nextData) ? prev : nextData));
        setNetworkError(null);

        if (!document.hidden) {
          const delay = nextData.status === 'running' ? RUNNING_POLL_INTERVAL_MS : IDLE_POLL_INTERVAL_MS;
          timeoutRef.current = setTimeout(() => {
            executePollRef.current?.(horizonRef.current);
          }, delay);
        }
      })
      .catch((err) => {
        if (isCanceledError(err, controller.signal)) {
          return;
        }
        if (!isMountedRef.current || currentRequestId !== requestIdRef.current) {
          return;
        }

        const errMsg = err?.response?.data?.detail || 'Error de conexión con el servidor AutoML. Reintentando...';
        setNetworkError(errMsg);

        if (!document.hidden) {
          timeoutRef.current = setTimeout(() => {
            executePollRef.current?.(horizonRef.current);
          }, IDLE_POLL_INTERVAL_MS);
        }
      });
  }, [clearScheduledTimer, abortInFlightRequest]);

  useEffect(() => {
    executePollRef.current = executePoll;
  }, [executePoll]);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      clearScheduledTimer();
      abortInFlightRequest();
    };
  }, [clearScheduledTimer, abortInFlightRequest]);

  useEffect(() => {
    horizonRef.current = horizon;
    clearScheduledTimer();
    abortInFlightRequest();

    if (!document.hidden) {
      executePoll(horizon);
    }

    return () => {
      clearScheduledTimer();
      abortInFlightRequest();
    };
  }, [horizon, executePoll, clearScheduledTimer, abortInFlightRequest]);

  useEffect(() => {
    const handleVisibilityChange = () => {
      if (document.hidden) {
        clearScheduledTimer();
        abortInFlightRequest();
      } else {
        executePoll(horizonRef.current);
      }
    };

    document.addEventListener('visibilitychange', handleVisibilityChange);
    return () => {
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    };
  }, [executePoll, clearScheduledTimer, abortInFlightRequest]);

  const refreshNow = useCallback(() => {
    executePoll(horizonRef.current);
  }, [executePoll]);

  return { data, networkError, refreshNow };
}

export default useAutoMLPolling;
