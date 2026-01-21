"""
Basic SAR ADC simulator
"""
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class SARStep:
    """Data class for each comparison step"""
    step: int
    bit_position: int
    trial_code: int
    trial_voltage: float
    decision: int  # 0 or 1

class SARADC:
    """Basic N-bit SAR ADC simulator"""
    
    def __init__(self, bits: int = 12, V_ref: float = 1.0):
        """
        Initialize SAR ADC
        
        Args:
            bits: Resolution in bits
            V_ref: Reference voltage
        """
        self.bits = bits
        self.V_ref = V_ref
        self.steps_history: List[SARStep] = []
        
    def reset(self):
        """Reset the ADC state"""
        self.steps_history = []
    
    def convert(self, V_in: float) -> int:
        """
        Perform standard binary search conversion
        
        Args:
            V_in: Input voltage to convert
            
        Returns:
            Digital code (integer)
        """
        self.reset()
        digital_code = 0
        
        # Binary search from MSB to LSB
        for step, bit in enumerate(range(self.bits-1, -1, -1)):
            # Test this bit
            trial_code = digital_code | (1 << bit)
            V_dac = self._code_to_voltage(trial_code)
            
            # Comparator decision
            if V_in > V_dac:
                digital_code = trial_code  # Keep bit as 1
                decision = 1
            else:
                decision = 0  # Keep bit as 0
            
            # Record step
            sar_step = SARStep(
                step=step,
                bit_position=bit,
                trial_code=trial_code,
                trial_voltage=V_dac,
                decision=decision
            )
            self.steps_history.append(sar_step)
            
        return digital_code
    
    def convert_signal(self, signal: np.ndarray) -> np.ndarray:
        """Convert entire signal array"""
        return np.array([self.convert(v) for v in signal])
    
    def _code_to_voltage(self, code: int) -> float:
        """Convert digital code to analog voltage"""
        return (code / (2**self.bits)) * self.V_ref
    
    def _voltage_to_code(self, voltage: float) -> int:
        """Convert analog voltage to ideal digital code"""
        return int((voltage / self.V_ref) * (2**self.bits))
    
    def get_comparison_count(self) -> int:
        """Get number of comparisons made in last conversion"""
        return len(self.steps_history)
    
    def plot_conversion(self, V_in: float, save_path: str = None):
        """Visualize the binary search process"""
        if not self.steps_history:
            self.convert(V_in)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Voltage search progression
        steps = list(range(len(self.steps_history)))
        voltages = [step.trial_voltage for step in self.steps_history]
        decisions = [step.decision for step in self.steps_history]
        
        axes[0].axhline(y=V_in, color='r', linestyle='-', 
                       label=f'Input: {V_in:.3f}V', linewidth=2)
        axes[0].plot(steps, voltages, 'bo-', markersize=8, 
                    label='DAC Trial Voltage')
        
        # Mark decisions
        for i, (volt, dec) in enumerate(zip(voltages, decisions)):
            color = 'green' if dec == 1 else 'red'
            axes[0].text(i, volt + 0.02, str(dec), 
                        color=color, fontweight='bold', ha='center')
        
        axes[0].set_xlabel('Comparison Step')
        axes[0].set_ylabel('Voltage (V)')
        axes[0].set_title(f'SAR ADC Binary Search ({self.bits}-bit)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Binary representation
        final_code = self.steps_history[-1].trial_code if self.steps_history else 0
        binary_str = format(final_code, f'0{self.bits}b')
        
        axes[1].axis('off')
        axes[1].text(0.5, 0.7, f'Final Code: {final_code}', 
                    ha='center', fontsize=14, fontweight='bold')
        axes[1].text(0.5, 0.5, f'Binary: {binary_str}', 
                    ha='center', fontsize=16, fontfamily='monospace')
        axes[1].text(0.5, 0.3, f'Voltage: {self._code_to_voltage(final_code):.4f}V', 
                    ha='center', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

# Quick test function
def test_basic_sar():
    """Test the basic SAR ADC"""
    print("Testing Basic SAR ADC...")
    
    # Create ADC instance
    adc = SARADC(bits=8, V_ref=1.0)
    
    # Test conversions
    test_voltages = [0.123, 0.5, 0.789, 0.333]
    
    for V_in in test_voltages:
        print(f"\nConverting {V_in:.3f}V:")
        code = adc.convert(V_in)
        recon_voltage = adc._code_to_voltage(code)
        error = abs(V_in - recon_voltage)
        
        print(f"  Code: {code} ({format(code, '08b')})")
        print(f"  Reconstructed: {recon_voltage:.4f}V")
        print(f"  Error: {error:.4f}V")
        print(f"  Comparisons: {adc.get_comparison_count()}")
    
    # Visualize one conversion
    adc.plot_conversion(0.67)

if __name__ == "__main__":
    test_basic_sar()