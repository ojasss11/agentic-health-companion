"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";

interface SpeechAlternative {
  transcript: string;
}

interface SpeechResult {
  isFinal: boolean;
  length: number;
  [index: number]: SpeechAlternative;
}

interface SpeechResultList {
  length: number;
  [index: number]: SpeechResult;
}

interface SpeechResultEvent extends Event {
  resultIndex: number;
  results: SpeechResultList;
}

interface SpeechErrorEvent extends Event {
  error: string;
  message: string;
}

interface BrowserSpeechRecognition extends EventTarget {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: SpeechResultEvent) => void) | null;
  onerror: ((event: SpeechErrorEvent) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

type SpeechRecognitionConstructor = new () => BrowserSpeechRecognition;

type SpeechHost = Window & {
  SpeechRecognition?: SpeechRecognitionConstructor;
  webkitSpeechRecognition?: SpeechRecognitionConstructor;
};

export function VoiceInput({
  value,
  onChange,
  disabled = false,
}: {
  value: string;
  onChange: (next: string) => void;
  disabled?: boolean;
}) {
  const supported = useSyncExternalStore(
    subscribeSpeechSupport,
    speechSupportSnapshot,
    speechSupportServer,
  );
  const [listening, setListening] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const recognitionRef = useRef<BrowserSpeechRecognition | null>(null);
  const valueRef = useRef(value);
  const onChangeRef = useRef(onChange);

  useEffect(() => {
    valueRef.current = value;
  }, [value]);

  useEffect(() => {
    onChangeRef.current = onChange;
  }, [onChange]);

  useEffect(() => {
    return () => {
      recognitionRef.current?.abort();
      recognitionRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (disabled) {
      recognitionRef.current?.stop();
    }
  }, [disabled]);

  function toggle() {
    if (listening) {
      recognitionRef.current?.stop();
      return;
    }
    const Recognition = recognitionConstructor();
    if (!Recognition) {
      return;
    }
    const recognition = new Recognition();
    const base = valueRef.current;
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.lang = navigator.language || "en-US";
    recognition.onresult = (event) => {
      onChangeRef.current(joinTranscript(base, sessionTranscript(event.results)));
    };
    recognition.onerror = (event) => {
      const text = speechNotice(event.error);
      if (text) {
        setNotice(text);
      }
    };
    recognition.onend = () => {
      setListening(false);
      if (recognitionRef.current === recognition) {
        recognitionRef.current = null;
      }
    };
    recognitionRef.current = recognition;
    setNotice(null);
    setListening(true);
    try {
      recognition.start();
    } catch {
      setListening(false);
      recognitionRef.current = null;
      setNotice("The microphone could not start.");
    }
  }

  const unavailable = supported === "missing";

  return (
    <div className="flex flex-col items-end gap-1">
      <button
        type="button"
        onClick={toggle}
        disabled={disabled || unavailable}
        aria-pressed={listening}
        aria-label={listening ? "Stop voice input" : "Start voice input"}
        title={unavailable ? "Voice input is unavailable" : listening ? "Stop listening" : "Speak symptoms"}
        className={`inline-flex h-8 w-8 items-center justify-center rounded-lg disabled:cursor-not-allowed disabled:opacity-50 ${
          listening
            ? "animate-pulse bg-bar-up text-white"
            : "bg-brand-soft text-brand hover:bg-brand-hover"
        }`}
      >
        <MicrophoneIcon />
      </button>
      {unavailable ? (
        <p className="max-w-48 text-right text-xs leading-4 text-muted">
          This browser does not support voice input.
        </p>
      ) : null}
      {notice ? (
        <p className="max-w-48 text-right text-xs leading-4 text-danger" role="alert">
          {notice}
        </p>
      ) : null}
    </div>
  );
}

function subscribeSpeechSupport(): () => void {
  return () => {};
}

function speechSupportSnapshot(): "ready" | "missing" {
  return recognitionConstructor() ? "ready" : "missing";
}

function speechSupportServer(): "unknown" {
  return "unknown";
}

function recognitionConstructor(): SpeechRecognitionConstructor | null {
  if (typeof window === "undefined") {
    return null;
  }
  const host = window as SpeechHost;
  return host.SpeechRecognition ?? host.webkitSpeechRecognition ?? null;
}

function sessionTranscript(results: SpeechResultList): string {
  let spoken = "";
  for (let index = 0; index < results.length; index += 1) {
    spoken += results[index]?.[0]?.transcript ?? "";
  }
  return spoken;
}

function joinTranscript(base: string, spoken: string): string {
  const existing = base.trim();
  const addition = spoken.replace(/\s+/g, " ").trim();
  if (!existing) {
    return addition;
  }
  if (!addition) {
    return existing;
  }
  return `${existing} ${addition}`;
}

function speechNotice(error: string): string | null {
  if (error === "not-allowed" || error === "service-not-allowed") {
    return "Allow microphone access to dictate symptoms.";
  }
  if (error === "audio-capture") {
    return "No microphone was found.";
  }
  if (error === "network") {
    return "Speech recognition needs a network connection.";
  }
  if (error === "aborted" || error === "no-speech") {
    return null;
  }
  return "Voice input stopped.";
}

function MicrophoneIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2">
      <path strokeLinecap="round" strokeLinejoin="round" d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3Z" />
      <path strokeLinecap="round" strokeLinejoin="round" d="M6 11a6 6 0 0 0 12 0" />
      <path strokeLinecap="round" strokeLinejoin="round" d="M12 17v4M8 21h8" />
    </svg>
  );
}
