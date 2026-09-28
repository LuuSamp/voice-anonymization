import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import DifficultyFullscreenPage from "./difficulty/DifficultyFullscreenPage";
import "./App.css";

const path = window.location.pathname.replace(/\/+$/, "") || "/";
const root = path === "/difficulty" ? <DifficultyFullscreenPage /> : <App />;

createRoot(document.getElementById("root")!).render(<StrictMode>{root}</StrictMode>);
