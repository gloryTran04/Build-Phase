import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { I18nProvider } from "./I18nProvider";
import { BrowserBootGate } from "./components/layout/BrowserBootGate";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <I18nProvider>
      <BrowserBootGate>
        <App />
      </BrowserBootGate>
    </I18nProvider>
  </React.StrictMode>
);
