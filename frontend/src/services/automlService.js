import apiClient from './apiClient';
import { normalizeStatusPayload } from '../utils/normalizers';

const LONG_OPERATION_TIMEOUT_MS = 60000;

export const automlService = {
  async getStatus(horizon, signal) {
    const response = await apiClient.get('/automl/status', {
      params: horizon != null ? { horizon } : undefined,
      signal,
    });
    return normalizeStatusPayload(response.data);
  },

  async startTournament(horizon = 30) {
    const response = await apiClient.post('/automl/start', null, {
      params: { horizon },
    });
    return response.data;
  },

  async appendManual(payload, horizon = 30) {
    const response = await apiClient.post('/data/append-manual', payload, {
      params: { horizon },
    });
    return response.data;
  },

  async uploadFile(file, horizon = 30) {
    const formData = new FormData();
    formData.append('file', file);
    const response = await apiClient.post('/data/upload-file', formData, {
      params: { horizon },
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      timeout: LONG_OPERATION_TIMEOUT_MS,
    });
    return response.data;
  },

  async importCbfExcel(horizon = 30) {
    const response = await apiClient.post('/data/import-cbf-excel', null, {
      params: { horizon },
    });
    return response.data;
  },

  async syncCbfWeb(horizon = 30) {
    const response = await apiClient.post('/data/sync-cbf-web', null, {
      params: { horizon },
      timeout: LONG_OPERATION_TIMEOUT_MS,
    });
    return response.data;
  },
};

export default automlService;
