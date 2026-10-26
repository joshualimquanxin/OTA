"""Emergency phone numbers by country: the worked example of a tool (team plan T2).

The training data and the app both read this table, so there is one copy. T2 (Nixon): check
each number on an official page and keep that page's link in ``source`` and the day you
checked in ``checked``. Notes from the check on 24 Oct 2026:
- Malaysia 999: the UK FCDO health advice for Malaysia says "Call 999 and ask for an ambulance".
- Nepal: the Government of Canada travel advice lists police 100, medical assistance 102 and
  firefighters 101; 1144 is the Nepal Tourist Police hotline (Nepal Tourism Board; the Canada
  page gives the Kathmandu office's landline instead). Confirmed on 26 Oct 2026 on two Nepal
  government pages, each saying "Dial 1144 (Toll Free, Hot line) for Tourist Police" and "Dial 100
  for Police assistance": Nepal Police, https://nepalpolice.gov.np/tourist-police, and the
  Department of Tourism, https://www.tourismdepartment.gov.np/pages/tourist-police/. Neither page
  lists 101 or 102, so those two still rest on the Government of Canada page (``source`` below).
- Japan: FCDO health advice says "Dial 119 and ask for an ambulance"; the Japan National Tourism
  Organization's emergencies page gives 110 for the police.
"""

from __future__ import annotations

CONTACTS = {
    "MY": {"country": "Malaysia",
           "numbers": [{"service": "police, ambulance and fire", "number": "999"}],
           "source": "https://www.gov.uk/foreign-travel-advice/malaysia/health", "checked": "2026-10-24"},
    "NP": {"country": "Nepal",
           "numbers": [{"service": "police", "number": "100"},
                       {"service": "tourist police", "number": "1144"},
                       {"service": "ambulance", "number": "102"},
                       {"service": "fire", "number": "101"}],
           "source": "https://travel.gc.ca/destinations/nepal", "checked": "2026-10-24"},
    "JP": {"country": "Japan",
           "numbers": [{"service": "police", "number": "110"},
                       {"service": "fire and ambulance", "number": "119"}],
           "source": "https://www.gov.uk/foreign-travel-advice/japan/health", "checked": "2026-10-24"},
}


def emergency_contacts(country_code: str) -> dict:
    """Emergency phone numbers for a country, with their source and the date they were checked.

    ``country_code`` is MY, NP or JP. Any other code gets the error the tool table promises,
    naming the countries we know.
    """
    entry = CONTACTS.get(country_code)
    if entry is None:
        return {"error": f"No emergency numbers for {country_code}. Known countries: {', '.join(CONTACTS)}."}
    return {"country_code": country_code, **entry}
