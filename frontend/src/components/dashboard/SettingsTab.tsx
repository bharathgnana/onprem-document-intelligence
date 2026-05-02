import React, { useState } from 'react';
import { Button, Card } from '../ui';
import { UserSettings } from '../../types';

const DEFAULT_SETTINGS: UserSettings = {
  autoAnalysis: true,
  autoBriefing: true,
  showOcrConfidence: false,
  emailOnComplete: true,
  alertOnError: true,
};

export const SettingsTab: React.FC = () => {
  const [settings, setSettings] = useState<UserSettings>(DEFAULT_SETTINGS);
  const [saved, setSaved] = useState(false);

  const handleSave = () => {
    // In a real app, this would persist to backend
    localStorage.setItem('userSettings', JSON.stringify(settings));
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const handleReset = () => {
    setSettings(DEFAULT_SETTINGS);
  };

  const SettingCheckbox = ({ 
    label, 
    checked, 
    onChange 
  }: { 
    label: string; 
    checked: boolean; 
    onChange: (checked: boolean) => void;
  }) => (
    <label className="flex items-center cursor-pointer">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="w-4 h-4 rounded border-gray-300 text-indigo-600 focus:ring-indigo-500"
      />
      <span className="ml-3 text-sm text-gray-700">{label}</span>
    </label>
  );

  return (
    <div>
      <h3 className="text-2xl font-bold text-gray-900 mb-6">Settings & Preferences</h3>
      
      <div className="space-y-6">
        {/* Analysis Settings */}
        <Card className="border border-gray-200">
          <h4 className="font-semibold text-gray-900 mb-4">Analysis Preferences</h4>
          <div className="space-y-4">
            <SettingCheckbox
              label="Enable auto-analysis on upload"
              checked={settings.autoAnalysis}
              onChange={(checked) => setSettings({ ...settings, autoAnalysis: checked })}
            />
            <SettingCheckbox
              label="Generate briefing notes automatically"
              checked={settings.autoBriefing}
              onChange={(checked) => setSettings({ ...settings, autoBriefing: checked })}
            />
            <SettingCheckbox
              label="Include OCR confidence scores"
              checked={settings.showOcrConfidence}
              onChange={(checked) => setSettings({ ...settings, showOcrConfidence: checked })}
            />
          </div>
        </Card>

        {/* Notification Settings */}
        <Card className="border border-gray-200">
          <h4 className="font-semibold text-gray-900 mb-4">Notifications</h4>
          <div className="space-y-4">
            <SettingCheckbox
              label="Email on processing complete"
              checked={settings.emailOnComplete}
              onChange={(checked) => setSettings({ ...settings, emailOnComplete: checked })}
            />
            <SettingCheckbox
              label="Alert on processing errors"
              checked={settings.alertOnError}
              onChange={(checked) => setSettings({ ...settings, alertOnError: checked })}
            />
          </div>
        </Card>

        {/* Save Button */}
        <div className="flex items-center space-x-4">
          <Button onClick={handleSave}>
            💾 Save Settings
          </Button>
          <Button variant="secondary" onClick={handleReset}>
            Reset to Default
          </Button>
          {saved && (
            <span className="text-green-600 text-sm font-medium animate-fade-in">
              ✓ Settings saved!
            </span>
          )}
        </div>
      </div>
    </div>
  );
};

