import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import IngestPanel from '../components/IngestPanel';
import {
  MAX_UPLOAD_BYTES,
  validateCalendarDate,
  validateTasaTab,
  validateManualRecord,
  validateUploadFile,
} from '../utils/validators';

function renderIngestPanel(overrides = {}) {
  const props = {
    status: 'idle',
    ingestStatus: { type: '', message: '' },
    isBusy: false,
    submittingManual: false,
    uploadingFile: false,
    scanningDownloads: false,
    syncingWeb: false,
    onManualIngest: vi.fn().mockResolvedValue(true),
    onFileProcess: vi.fn(),
    onScanDownloads: vi.fn(),
    onSyncWebCBF: vi.fn(),
    ...overrides,
  };
  return { ...render(<IngestPanel {...props} />), props };
}

describe('FE-10: Validadores estrictos en cliente', () => {
  it('define límite máximo de archivo en 10 MB alineado con backend', () => {
    expect(MAX_UPLOAD_BYTES).toBe(10 * 1024 * 1024);
  });

  it('valida fechas reales YYYY-MM-DD y rechaza fechas inexistentes en calendario', () => {
    expect(validateCalendarDate('2026-03-01')).toEqual({
      valid: true,
      formattedDdMmYyyy: '01-03-2026',
    });
    expect(validateCalendarDate('2024-02-29')).toEqual({
      valid: true,
      formattedDdMmYyyy: '29-02-2024',
    });

    expect(validateCalendarDate('2026-02-30').valid).toBe(false);
    expect(validateCalendarDate('2025-02-29').valid).toBe(false);
    expect(validateCalendarDate('2026-13-01').valid).toBe(false);
    expect(validateCalendarDate('01-03-2026').valid).toBe(false);
    expect(validateCalendarDate('').valid).toBe(false);
  });

  it('valida tasa TAB finita en rango [0, 100]', () => {
    expect(validateTasaTab('0')).toEqual({ valid: true, value: 0 });
    expect(validateTasaTab('3.125')).toEqual({ valid: true, value: 3.125 });
    expect(validateTasaTab('100')).toEqual({ valid: true, value: 100 });

    expect(validateTasaTab('-1').valid).toBe(false);
    expect(validateTasaTab('101').valid).toBe(false);
    expect(validateTasaTab('NaN').valid).toBe(false);
    expect(validateTasaTab('Infinity').valid).toBe(false);
    expect(validateTasaTab('').valid).toBe(false);
  });

  it('valida registro manual completo', () => {
    expect(validateManualRecord('2026-03-01', '3.5')).toEqual({
      valid: true,
      payload: { fecha: '01-03-2026', tasa_tab: 3.5 },
    });
    expect(validateManualRecord('2026-02-30', '3.5').valid).toBe(false);
    expect(validateManualRecord('2026-03-01', '-0.1').valid).toBe(false);
    expect(validateManualRecord('2026-03-01', '100.5').valid).toBe(false);
  });

  it('valida extensión (.csv, .xlsx, .xls) y tamaño <= 10 MB en archivos', () => {
    const validCsv = new File(['Fecha,Tasa_TAB\n2026-03-01,3.1\n'], 'tasas.csv', { type: 'text/csv' });
    expect(validateUploadFile(validCsv).valid).toBe(true);

    const invalidTxt = new File(['hola'], 'notas.txt', { type: 'text/plain' });
    expect(validateUploadFile(invalidTxt).valid).toBe(false);

    const noExt = new File(['hola'], 'csv', { type: 'text/plain' });
    expect(validateUploadFile(noExt).valid).toBe(false);

    const oversized = { name: 'grande.xlsx', size: MAX_UPLOAD_BYTES + 1 };
    expect(validateUploadFile(oversized).valid).toBe(false);
  });
});

describe('FE-09 y FE-10: IngestPanel accesible y validaciones sin llamadas HTTP inválidas', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('bloquea envío manual con tasa -1, 101 o fecha inválida mostrando alerta en español', () => {
    const { props } = renderIngestPanel();

    const tasaInput = screen.getByLabelText(/Tasa TAB UF 360/i);
    expect(tasaInput).toHaveAttribute('min', '0');
    expect(tasaInput).toHaveAttribute('max', '100');

    const fechaInput = screen.getByLabelText(/Fecha:/i);
    const submitBtn = screen.getByRole('button', { name: /Agregar & Reentrenar/i });

    fireEvent.change(fechaInput, { target: { value: '2026-03-01' } });
    fireEvent.change(tasaInput, { target: { value: '-1' } });
    fireEvent.click(submitBtn);

    expect(props.onManualIngest).not.toHaveBeenCalled();
    expect(screen.getByRole('alert')).toHaveTextContent(/entre 0 y 100/i);

    fireEvent.change(tasaInput, { target: { value: '101' } });
    fireEvent.click(submitBtn);

    expect(props.onManualIngest).not.toHaveBeenCalled();
    expect(screen.getByRole('alert')).toHaveTextContent(/entre 0 y 100/i);

    fireEvent.change(fechaInput, { target: { value: '2026-02-30' } });
    fireEvent.change(tasaInput, { target: { value: '3.25' } });
    fireEvent.click(submitBtn);

    expect(props.onManualIngest).not.toHaveBeenCalled();
    expect(screen.getByRole('alert')).toHaveTextContent(/complete la fecha|fecha válida/i);
  });

  it('rechaza archivo .txt o > 10 MB y resetea input.value para permitir re-selección', () => {
    const { props, container } = renderIngestPanel();
    const fileInput = container.querySelector('#fileInput');

    const txtFile = new File(['contenido'], 'archivo.txt', { type: 'text/plain' });
    fireEvent.change(fileInput, { target: { files: [txtFile] } });

    expect(props.onFileProcess).not.toHaveBeenCalled();
    expect(screen.getByRole('alert')).toHaveTextContent(/Formato inválido/i);
    expect(fileInput.value).toBe('');

    const bigFile = new File(['x'], 'pesado.csv', { type: 'text/csv' });
    Object.defineProperty(bigFile, 'size', { value: MAX_UPLOAD_BYTES + 10 });
    fireEvent.change(fileInput, { target: { files: [bigFile] } });

    expect(props.onFileProcess).not.toHaveBeenCalled();
    expect(screen.getByRole('alert')).toHaveTextContent(/10 MB/i);
    expect(fileInput.value).toBe('');
  });

  it('permite operar la zona drop-zone mediante teclado (Enter y Space) usando useRef sin rutas personales', () => {
    const { container } = renderIngestPanel();
    const dropZone = screen.getByRole('button', { name: /Cargar archivo CSV o Excel/i });
    const fileInput = container.querySelector('#fileInput');
    const clickSpy = vi.spyOn(fileInput, 'click').mockImplementation(() => {});

    expect(dropZone).toHaveAttribute('tabIndex', '0');

    fireEvent.keyDown(dropZone, { key: 'Enter' });
    expect(clickSpy).toHaveBeenCalledTimes(1);

    fireEvent.keyDown(dropZone, { key: ' ' });
    expect(clickSpy).toHaveBeenCalledTimes(2);

    expect(container.textContent).not.toMatch(/C:\\Users\\preusc/i);
  });
});
