"use client";

import { useEffect, useState } from "react";

import { getNearbyHospitals } from "@/lib/api";
import type { EmergencyContact, HospitalLookup, NearbyHospital } from "@/lib/types";

const SEARCH_RADIUS_M = 5000;

const EMERGENCY_CONTACTS: EmergencyContact[] = [
  { name: "Emergency Services", phone: "112" },
  { name: "Ambulance", phone: "108" },
  { name: "Nearest Hospital - Use Google Maps", url: "https://www.google.com/maps/search/hospitals+near+me" },
];

export function NearbyHospitals() {
  const [places, setPlaces] = useState<HospitalLookup[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(true);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;

    if (!("geolocation" in navigator)) {
      queueMicrotask(() => {
        if (cancelled) {
          return;
        }
        setPending(false);
        setPlaces(EMERGENCY_CONTACTS);
        setError("Location is not available in this browser. Emergency contacts are listed below.");
      });
      return () => {
        cancelled = true;
      };
    }

    navigator.geolocation.getCurrentPosition(
      (position) => {
        const { latitude, longitude } = position.coords;
        getNearbyHospitals(latitude, longitude, SEARCH_RADIUS_M)
          .then((rows) => {
            if (!cancelled) {
              setPlaces(rows);
            }
          })
          .catch(() => {
            if (!cancelled) {
              setPlaces(EMERGENCY_CONTACTS);
              setError("Hospital search is unavailable. Emergency contacts are listed below.");
            }
          })
          .finally(() => {
            if (!cancelled) {
              setPending(false);
            }
          });
      },
      () => {
        if (!cancelled) {
          setPending(false);
          setPlaces(EMERGENCY_CONTACTS);
          setError("Allow location access to see nearby hospitals. Emergency contacts are listed below.");
        }
      },
      { enableHighAccuracy: false, timeout: 12_000, maximumAge: 300_000 },
    );

    return () => {
      cancelled = true;
    };
  }, [attempt]);

  return (
    <section className="rounded-2xl border border-line bg-surface p-4">
      <h2 className="text-sm font-semibold">Nearby hospitals</h2>
      <p className="mt-1 text-xs leading-5 text-muted">
        {places && places.length > 0 && places.every((item) => !isHospital(item))
          ? "Emergency contacts if a live hospital search is unavailable."
          : "Hospitals and clinics within 5 km, from OpenStreetMap."}
      </p>
      {pending ? <p className="mt-3 text-sm text-muted">Finding hospitals near you…</p> : null}
      {error ? (
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <p className="text-sm text-danger" role="alert">
            {error}
          </p>
          <button
            type="button"
            onClick={() => {
              setPending(true);
              setError(null);
              setPlaces(null);
              setAttempt((current) => current + 1);
            }}
            className="rounded-lg border border-line px-3 py-1.5 text-sm font-medium text-foreground"
          >
            Try again
          </button>
        </div>
      ) : null}
      {places && places.length === 0 ? (
        <p className="mt-3 text-sm text-muted">No hospitals or clinics were found within 5 km.</p>
      ) : null}
      {places && places.length > 0 ? (
        <ul className="mt-3 space-y-2">
          {places.map((place) =>
            isHospital(place) ? (
              <li
                key={`${place.type}-${place.lat}-${place.lng}-${place.name}`}
                className="flex items-start justify-between gap-3 rounded-xl border border-line-soft px-3 py-3 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md"
              >
                <div>
                  <p className="text-sm font-semibold">{place.name}</p>
                  <p className="mt-1 text-xs text-muted">
                    {place.type === "hospital" ? "Hospital" : "Clinic"} · {formatDistance(place.distance_km)}
                  </p>
                </div>
                <a
                  href={mapsHref(place)}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="shrink-0 text-sm font-semibold text-brand"
                >
                  Google Maps
                </a>
              </li>
            ) : (
              <li
                key={place.name}
                className="flex items-start justify-between gap-3 rounded-xl border border-line-soft px-3 py-3 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md"
              >
                <div>
                  <p className="text-sm font-semibold">{place.name}</p>
                  {place.phone ? (
                    <a href={`tel:${place.phone}`} className="mt-1 block text-xs font-medium text-brand">
                      {place.phone}
                    </a>
                  ) : null}
                </div>
                {place.url ? (
                  <a
                    href={place.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="shrink-0 text-sm font-semibold text-brand"
                  >
                    Google Maps
                  </a>
                ) : null}
              </li>
            ),
          )}
        </ul>
      ) : null}
    </section>
  );
}

function isHospital(item: HospitalLookup): item is NearbyHospital {
  return "distance_km" in item && typeof item.lat === "number";
}

function mapsHref(place: NearbyHospital): string {
  return `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(`${place.lat},${place.lng}`)}`;
}

function formatDistance(kilometers: number): string {
  if (kilometers < 10) {
    const oneDecimal = kilometers.toFixed(1);
    return `${oneDecimal === "0.0" ? kilometers.toFixed(2) : oneDecimal} km`;
  }
  return `${Math.round(kilometers)} km`;
}
