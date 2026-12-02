import os
import glob
import json
import subprocess
import re
import pandas as pd
from datetime import datetime
from backend.data.ingestion import CSV_PATH

PROCESSED_REGISTRY_FILE = os.path.join(os.path.dirname(CSV_PATH), "processed_downloads.json")

def check_and_import_local_downloads() -> tuple:
    """
    Escanea la carpeta de Descargas de Windows del usuario (C:\\Users\\preusc\\Downloads)
    buscando nuevos archivos que coincidan con 'Tasas-TAB-TADO-Historicas-*.xlsx'.
    Si detecta un archivo que no ha sido procesado (usando una huella digital mtime + size),
    lo procesa, lo acopla con el historico eliminando duplicados, y lo marca como procesado.
    Retorna una tupla (ruta_archivo, net_added) o (None, 0) si no hay cambios.
    Si ocurre un error, retorna (ruta_archivo, -1).
    """
    downloads_dir = r"C:\Users\preusc\Downloads"
    if not os.path.exists(downloads_dir):
        return None, 0

    pattern = os.path.join(downloads_dir, "Tasas-TAB-TADO-Historicas-*.xlsx")
    files = glob.glob(pattern)
    if not files:
        return None, 0

    # Ordenar por fecha de modificacion para procesar el mas reciente
    files.sort(key=os.path.getmtime, reverse=True)
    newest_file = files[0]

    # Calcular huella digital del archivo
    mtime = os.path.getmtime(newest_file)
    size = os.path.getsize(newest_file)
    file_key = f"{newest_file}_{mtime}_{size}"

    # Cargar registro de archivos ya procesados
    registry = {}
    if os.path.exists(PROCESSED_REGISTRY_FILE):
        try:
            with open(PROCESSED_REGISTRY_FILE, "r", encoding="utf-8") as f:
                registry = json.load(f)
        except Exception:
            pass

    if registry.get(file_key):
        # Archivo ya procesado previamente
        return None, 0

    # Procesar archivo
    try:
        df = parse_cbf_excel(newest_file)
        net_added = append_and_deduplicate(df)

        # Guardar en registro para evitar bucles de lectura
        registry[file_key] = True
        with open(PROCESSED_REGISTRY_FILE, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=4)

        return newest_file, net_added
    except Exception as e:
        print(f"Error procesando archivo detectado en Descargas: {e}")
        return newest_file, -1


def append_and_deduplicate(new_df: pd.DataFrame) -> int:
    """
    Combina nuevos datos con el archivo CSV histórico.
    Elimina registros duplicados de fecha, conservando la versión más reciente del dato (nueva data),
    ordena cronológicamente, y guarda de vuelta en el formato original de Excel del CSV.
    Retorna el número de nuevos registros netos agregados o actualizados.
    """
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"No se encontró el archivo histórico base en: {CSV_PATH}")

    # 1. Cargar el histórico existente de forma robusta
    historical_df = pd.read_csv(CSV_PATH, sep=';', decimal=',', encoding='utf-8')
    historical_df.columns = ['Fecha', 'Tasa_TAB']
    historical_df['Fecha'] = pd.to_datetime(historical_df['Fecha'], format='%d-%m-%Y', errors='coerce')
    historical_df = historical_df.dropna(subset=['Fecha', 'Tasa_TAB'])

    # 2. Asegurar tipos en los nuevos datos
    new_df = new_df.copy()
    new_df['Fecha'] = pd.to_datetime(new_df['Fecha'], errors='coerce')
    new_df['Tasa_TAB'] = pd.to_numeric(new_df['Tasa_TAB'], errors='coerce')
    new_df = new_df.dropna(subset=['Fecha', 'Tasa_TAB'])

    # 3. Concatenar: primero el histórico y luego la nueva data
    # Al eliminar duplicados de Fecha manteniendo 'last', el valor de la nueva data
    # prevalecerá sobre el histórico.
    combined = pd.concat([historical_df, new_df], ignore_index=True)
    
    # Asegurar orden cronológico para el deduplicado y guardado
    combined = combined.sort_values('Fecha')
    
    # Eliminar duplicados manteniendo el ÚLTIMO cargado (el nuevo)
    initial_count = len(historical_df)
    combined = combined.drop_duplicates(subset=['Fecha'], keep='last')
    final_count = len(combined)

    # 4. Formatear Fecha de vuelta a DD-MM-YYYY y guardar
    output_df = combined.copy()
    output_df['Fecha'] = output_df['Fecha'].dt.strftime('%d-%m-%Y')
    
    # Escribir con codificación UTF-8, separador ; y comas para decimales
    output_df.to_csv(CSV_PATH, sep=';', decimal=',', index=False, encoding='utf-8')

    net_added = final_count - initial_count
    return net_added

def parse_cbf_excel(excel_path: str) -> pd.DataFrame:
    """
    Lee y procesa el archivo Excel oficial de la CBF (Chilean Benchmarks).
    Busca la columna de Fecha en C (index 2) y la columna J de TAB UF 360 Días (index 9).
    Los datos inician desde la fila 6 (index 5 de pandas).
    """
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"No se encontró el archivo Excel en: {excel_path}")

    # Leer el Excel completo sin cabeceras
    df = pd.read_excel(excel_path, header=None)
    
    # Los datos de la tasa e históricos inician desde la fila 6 (index 5)
    data_rows = df.iloc[5:]
    
    # Extraer las columnas index 2 (Fecha) e index 9 (TAB UF 360 Días)
    extracted = data_rows[[2, 9]].copy()
    extracted.columns = ['Fecha', 'Tasa_TAB']
    
    # Convertir formatos de manera segura
    extracted['Fecha'] = pd.to_datetime(extracted['Fecha'], errors='coerce')
    extracted['Tasa_TAB'] = pd.to_numeric(extracted['Tasa_TAB'], errors='coerce')
    
    # Descartar filas nulas
    extracted = extracted.dropna(subset=['Fecha', 'Tasa_TAB'])
    return extracted

def sync_cbf_historical_data_from_web() -> int:
    """
    Se conecta al portal oficial de la CBF de manera dinámica,
    encuentra el enlace del Excel de tasas históricas más reciente,
    lo descarga usando curl.exe (evadiendo de forma nativa el WAF de Cloudflare mediante estrategias múltiples),
    acopla los datos con el CSV histórico original y elimina duplicados.
    Retorna el número neto de registros agregados o actualizados.
    """
    url = "https://cbf.cl/chilean-benchmarks/datos-historicos/?lang=es"
    user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    
    print("Iniciando scraping dinámico de la CBF usando curl.exe con multi-estrategia...")
    try:
        # 1. Obtener HTML con reintentos y estrategias variadas frente al WAF
        html = None
        last_error = None
        
        # Estrategias:
        # 1. curl limpio (User-Agent nativo de curl, no activa sospecha de falsificación TLS)
        # 2. curl con User-Agent Chrome (Mozilla/5.0...)
        # 3. curl con User-Agent alternativo mínimo (Mozilla/5.0)
        curl_strategies = [
            ["curl.exe", "-s", "-L", url],
            ["curl.exe", "-s", "-L", url, "-H", f"User-Agent: {user_agent}"],
            ["curl.exe", "-s", "-L", url, "-H", "User-Agent: Mozilla/5.0"]
        ]
        
        for idx, cmd in enumerate(curl_strategies, 1):
            print(f"Intentando descargar HTML de CBF con Estrategia {idx}...")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=20
            )
            
            if result.returncode == 0 and result.stdout:
                # Comprobar que no sea un 403 Forbidden o un error de Cloudflare
                if "403 - Forbidden" not in result.stdout and "403 Forbidden" not in result.stdout:
                    html = result.stdout
                    print(f"Estrategia {idx} para HTML exitosa.")
                    break
                else:
                    last_error = f"Estrategia {idx} bloqueada con 403 Forbidden."
            else:
                last_error = f"Estrategia {idx} falló con código {result.returncode}. Stderr: {result.stderr}"
                
        if not html:
            raise RuntimeError(f"No se pudo descargar el portal CBF tras intentar múltiples estrategias de evasión de WAF. Último error: {last_error}")
            
        # 2. Buscar enlace del Excel histórico
        pattern = r'href="(https://cbf\.cl/wp-content/uploads/\d{4}/\d{2}/Tasas-TAB-TADO-Historicas-desde-17-05-2010-hasta-[^"]+\.xlsx)"'
        match = re.search(pattern, html)
        
        if not match:
            # Guardar temporalmente el HTML para depuración en caso de fallos futuros
            try:
                debug_path = os.path.join(os.path.dirname(CSV_PATH), "temp_cbf.html")
                with open(debug_path, "w", encoding="utf-8") as f:
                    f.write(html)
            except Exception:
                pass
            raise ValueError("No se pudo localizar el enlace de descarga del Excel de Tasas Históricas en el HTML de la CBF.")
            
        excel_url = match.group(1)
        print(f"Enlace dinámico del Excel detectado: {excel_url}")
        
        # 3. Descargar Excel temporalmente con estrategias similares
        temp_excel_path = os.path.join(os.path.dirname(CSV_PATH), "cbf_historical_temp.xlsx")
        print(f"Descargando Excel de forma invisible a {temp_excel_path}...")
        
        dl_success = False
        last_dl_error = None
        
        dl_strategies = [
            ["curl.exe", "-s", "-L", excel_url, "-o", temp_excel_path],
            ["curl.exe", "-s", "-L", excel_url, "-H", f"User-Agent: {user_agent}", "-o", temp_excel_path],
            ["curl.exe", "-s", "-L", excel_url, "-H", "User-Agent: Mozilla/5.0", "-o", temp_excel_path]
        ]
        
        for idx, cmd in enumerate(dl_strategies, 1):
            if os.path.exists(temp_excel_path):
                try:
                    os.remove(temp_excel_path)
                except Exception:
                    pass
                    
            print(f"Intentando descargar Excel con Estrategia {idx}...")
            dl_result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=40
            )
            
            if dl_result.returncode == 0 and os.path.exists(temp_excel_path) and os.path.getsize(temp_excel_path) > 1000:
                # Si el archivo es demasiado pequeño, puede ser una página HTML de error
                if os.path.getsize(temp_excel_path) < 15000:
                    try:
                        with open(temp_excel_path, "r", encoding="utf-8", errors="ignore") as f:
                            head = f.read(200)
                            if "<!DOCTYPE" in head or "<html" in head or "403" in head:
                                last_dl_error = f"Estrategia {idx} bloqueada por WAF durante descarga de Excel."
                                continue
                    except Exception:
                        pass
                
                dl_success = True
                print(f"Estrategia {idx} para descarga de Excel exitosa. Tamaño: {os.path.getsize(temp_excel_path)} bytes.")
                break
            else:
                last_dl_error = f"Estrategia {idx} falló con código {dl_result.returncode}."
                
        if not dl_success:
            raise RuntimeError(f"Error al descargar el archivo Excel binario desde la CBF tras intentar múltiples estrategias. Último error: {last_dl_error}")
            
        # 4. Procesar y deduplicar
        try:
            df = parse_cbf_excel(temp_excel_path)
            net_added = append_and_deduplicate(df)
            print(f"Sincronización web exitosa. Neto agregado: {net_added} filas.")
            
            # Limpiar archivo temp_cbf.html de depuración previo si existe y fue exitoso
            debug_path = os.path.join(os.path.dirname(CSV_PATH), "temp_cbf.html")
            if os.path.exists(debug_path):
                try:
                    os.remove(debug_path)
                except Exception:
                    pass
                    
            return net_added
        finally:
            # 5. Limpieza
            if os.path.exists(temp_excel_path):
                os.remove(temp_excel_path)
                print("Archivo Excel temporal eliminado correctamente del disco.")
                
    except Exception as e:
        print(f"Error crítico durante la sincronización automática de la CBF: {e}")
        raise e

