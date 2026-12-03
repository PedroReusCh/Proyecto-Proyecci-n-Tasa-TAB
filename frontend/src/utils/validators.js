export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
export const ALLOWED_UPLOAD_EXTENSIONS = ['.csv', '.xlsx', '.xls'];
export const MIN_TASA_TAB = 0;
export const MAX_TASA_TAB = 100;

const ISO_DATE_REGEX = /^(\d{4})-(\d{2})-(\d{2})$/;

/**
 * Valida una fecha calendario real en formato YYYY-MM-DD y la transforma a DD-MM-YYYY.
 */
export function validateCalendarDate(dateStr) {
  if (typeof dateStr !== 'string') {
    return { valid: false, error: 'Ingrese una fecha válida en formato YYYY-MM-DD.' };
  }

  const match = ISO_DATE_REGEX.exec(dateStr.trim());
  if (!match) {
    return { valid: false, error: 'Ingrese una fecha válida en formato YYYY-MM-DD.' };
  }

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const parsed = new Date(Date.UTC(year, month - 1, day));

  if (
    parsed.getUTCFullYear() !== year ||
    parsed.getUTCMonth() !== month - 1 ||
    parsed.getUTCDate() !== day
  ) {
    return { valid: false, error: 'Ingrese una fecha calendario válida.' };
  }

  return {
    valid: true,
    formattedDdMmYyyy: `${match[3]}-${match[2]}-${match[1]}`,
  };
}

/**
 * Valida que la tasa TAB sea un número finito en el rango [0, 100].
 */
export function validateTasaTab(rawValue) {
  if (rawValue === null || rawValue === undefined || String(rawValue).trim() === '') {
    return { valid: false, error: 'La tasa TAB es obligatoria.' };
  }

  const numericValue = Number(rawValue);
  if (!Number.isFinite(numericValue) || numericValue < MIN_TASA_TAB || numericValue > MAX_TASA_TAB) {
    return {
      valid: false,
      error: `La tasa TAB debe ser un número finito entre ${MIN_TASA_TAB} y ${MAX_TASA_TAB} (%).`,
    };
  }

  return { valid: true, value: numericValue };
}

/**
 * Valida un registro manual completo (fecha calendario y tasa TAB).
 */
export function validateManualRecord(inputFecha, inputTasa) {
  if (!inputFecha || String(inputTasa ?? '').trim() === '') {
    return { valid: false, error: 'Por favor complete la fecha y la tasa.' };
  }

  const dateValidation = validateCalendarDate(inputFecha);
  if (!dateValidation.valid) {
    return { valid: false, error: dateValidation.error };
  }

  const tasaValidation = validateTasaTab(inputTasa);
  if (!tasaValidation.valid) {
    return { valid: false, error: tasaValidation.error };
  }

  return {
    valid: true,
    payload: {
      fecha: dateValidation.formattedDdMmYyyy,
      tasa_tab: tasaValidation.value,
    },
  };
}

/**
 * Valida extensión permitida (.csv, .xlsx, .xls) y tamaño máximo (10 MB) de un archivo.
 */
export function validateUploadFile(file) {
  if (!file || typeof file.name !== 'string' || file.name.trim().length === 0) {
    return { valid: false, error: 'Seleccione un archivo válido.' };
  }

  const fileName = file.name.trim();
  const lastDotIdx = fileName.lastIndexOf('.');
  if (lastDotIdx <= 0 || lastDotIdx === fileName.length - 1) {
    return {
      valid: false,
      error: 'Formato inválido. Suba archivos CSV o Excel (.csv, .xlsx, .xls).',
    };
  }

  const ext = fileName.slice(lastDotIdx).toLowerCase();
  if (!ALLOWED_UPLOAD_EXTENSIONS.includes(ext)) {
    return {
      valid: false,
      error: 'Formato inválido. Suba archivos CSV o Excel (.csv, .xlsx, .xls).',
    };
  }

  if (typeof file.size === 'number' && file.size > MAX_UPLOAD_BYTES) {
    return {
      valid: false,
      error: 'El archivo excede el tamaño máximo permitido de 10 MB.',
    };
  }

  return { valid: true };
}
