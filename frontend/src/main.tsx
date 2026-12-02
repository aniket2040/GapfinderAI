import { createRoot } from "react-dom/client";

import "./styles/index.css";

import { App, createAppSessionManager } from "./App";
import { createAppRouter } from "./routing/routes";
import { createScreenElements } from "./routing/screenElements";

const container = document.getElementById("root");
if (!container) {
  throw new Error("Root element #root not found");
}

createRoot(container).render(
  <App manager={createAppSessionManager()} router={createAppRouter(createScreenElements())} />,
);
