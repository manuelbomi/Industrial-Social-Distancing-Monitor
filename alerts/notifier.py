"""
Violation alerting: email, and SMS-via-email, with a snapshot attached.

Design choice worth calling out: SMS is implemented as a side effect of
email (via each carrier's email-to-SMS gateway address, e.g.
5551234567@vtext.com) rather than through a dedicated SMS API like Twilio.
This means zero third-party accounts, zero per-message cost, and one
credential set (a single SMTP login) to secure and rotate -- at the cost of
being a best-effort, unauthenticated delivery path (carriers can and do
silently drop these messages under load, and MMS-style attachments are
usually stripped). For a life-safety-adjacent escalation path in a large
industrial deployment, evaluate a paid SMS/webhook API or a PLC/SCADA
integration instead; for a single-site or pilot deployment this is
sufficient and dramatically simpler to operate.
"""
import os
import smtplib
import time
from datetime import datetime
from email.message import EmailMessage


class ViolationNotifier:
    """Sends a violation alert (snapshot + device ID + location + timestamp)
    to a list of email addresses and/or carrier SMS-gateway addresses,
    throttled by a cooldown so a sustained violation doesn't flood
    recipients with a repeat alert every video frame.
    """

    def __init__(self, smtp_host, smtp_port, smtp_user, smtp_password,
                 email_to, sms_to, device_id, location_name, cooldown_seconds=30):
        """
        Args:
            smtp_host, smtp_port: SMTP-over-STARTTLS server (config.py
                defaults to Gmail's smtp.gmail.com:587).
            smtp_user, smtp_password: login credentials for that SMTP
                account. For Gmail this MUST be a 16-character "App
                Password", not the account's normal login password.
            email_to: list of plain email addresses to notify.
            sms_to: list of carrier email-to-SMS gateway addresses to
                notify (e.g. "5551234567@vtext.com") -- sent through the
                exact same SMTP call as email_to, just appended to the
                recipient list, since to the mail server they're
                indistinguishable from any other email address.
            device_id, location_name: identify which physical camera/zone
                the alert came from (config.DEVICE_ID / config.LOCATION_NAME).
            cooldown_seconds: minimum time between two sent alerts
                (config.ALERT_COOLDOWN_SECONDS).
        """
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.smtp_user = smtp_user
        self.smtp_password = smtp_password
        self.email_to = email_to
        self.sms_to = sms_to
        self.device_id = device_id
        self.location_name = location_name
        self.cooldown_seconds = cooldown_seconds
        # Tracked in-process (not persisted to disk), so a service restart
        # resets the cooldown -- an intentional trade-off toward "don't miss
        # a real alert after a crash/restart" over "never send two alerts
        # close together no matter what".
        self._last_sent_at = 0.0

    def _on_cooldown(self):
        return (time.time() - self._last_sent_at) < self.cooldown_seconds

    def notify(self, violation_count, snapshot_path=None):
        """Sends one alert if not on cooldown and recipients/credentials are
        configured. Safe to call every frame a violation is detected --
        all the "should we actually send" logic lives here so main.py's
        loop doesn't need to know about cooldowns or configuration state.

        Args:
            violation_count: number of people currently involved in a
                too-close pair, included in the alert body.
            snapshot_path: path to a JPEG captured at the moment of
                violation, attached to the email if it exists.

        Returns:
            True if an alert was actually sent, False if it was skipped
            (on cooldown, missing credentials, or no recipients configured)
            or if sending failed.
        """
        if self._on_cooldown():
            return False
        if not self.smtp_user or not self.smtp_password:
            print("[notifier] SMTP credentials not configured, skipping alert")
            return False

        recipients = list(self.email_to) + list(self.sms_to)
        if not recipients:
            print("[notifier] No recipients configured, skipping alert")
            return False

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        subject = f"[ALERT] Social distancing violation - {self.location_name}"
        body = (
            f"Device: {self.device_id}\n"
            f"Location: {self.location_name}\n"
            f"Time: {timestamp}\n"
            f"People in violation: {violation_count}\n"
        )

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.smtp_user
        msg["To"] = ", ".join(recipients)
        msg.set_content(body)

        if snapshot_path and os.path.exists(snapshot_path):
            with open(snapshot_path, "rb") as f:
                msg.add_attachment(f.read(), maintype="image", subtype="jpeg",
                                    filename=os.path.basename(snapshot_path))

        try:
            # STARTTLS: connect in plaintext on the standard submission port
            # (587), then upgrade the connection to TLS before authenticating
            # -- credentials and message content are never sent in the
            # clear.
            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                server.starttls()
                server.login(self.smtp_user, self.smtp_password)
                server.send_message(msg)
            self._last_sent_at = time.time()
            print(f"[notifier] Alert sent to {len(recipients)} recipient(s)")
            return True
        except Exception as exc:
            # Deliberately broad: SMTP failures come in many forms (auth
            # error, DNS failure, timeout, connection refused if the site's
            # firewall blocks outbound 587) and a network hiccup here must
            # never crash the detection loop -- a failed alert should be
            # logged and the system should keep watching for violations.
            print(f"[notifier] Failed to send alert: {exc}")
            return False
