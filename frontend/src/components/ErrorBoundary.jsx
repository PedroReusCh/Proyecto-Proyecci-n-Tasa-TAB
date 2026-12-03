import { Component } from 'react';

/**
 * Límite de error global en español para evitar pantallas en blanco
 * ante excepciones inesperadas de renderizado en componentes hijos.
 */
class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = {
      hasError: false,
      errorMessage: '',
    };
    this.handleReset = this.handleReset.bind(this);
  }

  static getDerivedStateFromError(error) {
    return {
      hasError: true,
      errorMessage: error?.message || 'Error inesperado durante el renderizado.',
    };
  }

  componentDidCatch(error, errorInfo) {
    console.error('ErrorBoundary capturó un error en la interfaz:', error, errorInfo);
  }

  handleReset() {
    this.setState({ hasError: false, errorMessage: '' });
    if (typeof this.props.onReset === 'function') {
      this.props.onReset();
    }
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="error-boundary-container" role="alert">
          <div className="panel error-boundary-panel">
            <h2 className="error-boundary-title">
              Ha ocurrido un error inesperado en la interfaz
            </h2>
            <p className="error-boundary-message">
              El panel predictivo encontró una condición anómala al renderizar los datos. Puede reintentar la carga de la vista de forma segura.
            </p>
            {this.state.errorMessage && (
              <pre className="error-boundary-detail">{this.state.errorMessage}</pre>
            )}
            <button
              type="button"
              className="btn-primary"
              onClick={this.handleReset}
            >
              Reintentar / Recargar vista
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

export default ErrorBoundary;
